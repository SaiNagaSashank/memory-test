"""Cognee 1.6.14 provider adapter for isolated NovaCart runs."""
import asyncio
import json
import os
import re
import sqlite3
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from time import perf_counter
from uuid import UUID
from .base import MemoryProvider, ProviderError, ProviderStateError, ScopeIsolationError
from .models import (HealthCheckResult, HealthStatus, IngestionResult, IngestionStatus,
                     MemoryDocument, MemoryInspection, ProviderCapabilities, ResetResult, ResetStatus,
                     SearchResponse, SearchResult, SourceReference, GraphEntity, GraphRelationship, TokenUsage)

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ID = re.compile(r"(?m)^Source ID: ([A-Z]+-[0-9]+)\s*$")
SOURCE_URI = re.compile(r"(?m)^Source URI: (s3://[^\s]+)\s*$")
NATIVE_STRATEGIES = {
    "chunks": ("CHUNKS", False),
    "chunks_lexical": ("CHUNKS_LEXICAL", False),
    "summaries": ("SUMMARIES", False),
    "graph_context": ("GRAPH_COMPLETION", True),
    "graph_answer": ("GRAPH_COMPLETION", False),
}


def _json_value(value):
    """Keep graph properties JSON-safe without inventing values."""
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    return str(value)


def _source_ids_from_keys(keys, document_uuid_to_id):
    found = set()
    for key in keys or []:
        parts = str(key).split(":")
        if len(parts) >= 4:
            source_id = document_uuid_to_id.get(parts[3])
            if source_id:
                found.add(source_id)
    return sorted(found)

class CogneeProvider(MemoryProvider):
    def __init__(self, config, cognee_config=None, *, root=ROOT):
        super().__init__(config)
        self._settings=cognee_config
        self._root=Path(root).resolve()
        self._cognee=None
        self._ready=False
        self._seen=set()
        self._state=None
        self._request_stats=None
        self._existing=False
        self._dataset_uuid=None
        self._dataset_name=None
        self._report=None
        self._source_by_id={}
        self._document_uuid_to_id={}
        self._chunk_uuid_to_id={}
        self._source_uris={}
        self.initialization_seconds=None
        self.last_search_metrics=None
        self._search_lock=asyncio.Lock()

    @classmethod
    async def open_existing_run(cls, run_id: str, *, root=ROOT):
        """Open the completed full run; never register or process documents."""
        from .cognee_config import load_cognee_config
        if not isinstance(run_id,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*',run_id) or run_id.endswith('.'):
            raise ValueError('invalid run identifier')
        root=Path(root).resolve()
        report_path=root/'results'/f'cognee-final-{run_id}.json'
        report=json.loads(report_path.read_text(encoding='utf-8'))
        if report.get('run_id')!=run_id or report.get('status')!='searchable' or report.get('dataset_id')!='novacart-full':
            raise ScopeIsolationError('run identity or completion status is invalid')
        if report.get('configuration',{}).get('neo4j_uri')!='bolt://127.0.0.1:7689':
            raise ScopeIsolationError('completed run does not use the dedicated full graph')
        settings=load_cognee_config(root,environment={**os.environ,'NEO4J_URI':'bolt://127.0.0.1:7689'})
        from .models import ProviderConfig
        config=ProviderConfig(provider_name='cognee',evaluation_run_id=run_id,dataset_id='novacart-full',namespace='cognee',backend_config={'backend_access_control':False})
        provider=cls(config,settings,root=root)
        await provider.initialize(existing=True)
        return provider

    def _verify_existing_run(self, state):
        """Check identity, configuration and completed pipeline before Cognee opens stores."""
        from src.storage import load_dataset
        run_id=self.config.evaluation_run_id
        if self.config.dataset_id!='novacart-full' or self._settings.neo4j_uri!='bolt://127.0.0.1:7689':
            raise ScopeIsolationError('existing evaluation must use the dedicated full graph')
        path=self._root/'results'/f'cognee-final-{run_id}.json'
        report=json.loads(path.read_text(encoding='utf-8'))
        expected_dataset=f'novacart-full-{run_id}'
        cfg=report.get('configuration') or {}
        checks={
            'cognee_version':self._settings.cognee_version,
            'llm_model':self._settings.llm_model,
            'llm_region':self._settings.llm_region,
            'embedding_model':self._settings.embedding_model,
            'embedding_region':self._settings.embedding_region,
            'embedding_dimensions':self._settings.embedding_dimensions,
            'neo4j_uri':self._settings.neo4j_uri,
        }
        if (report.get('run_id')!=run_id or report.get('dataset_id')!='novacart-full'
                or report.get('status')!='searchable' or report.get('document_count')!=71
                or report.get('ingestion',{}).get('metadata',{}).get('dataset')!=expected_dataset
                or any(cfg.get(key)!=value for key,value in checks.items())
                or Path(cfg.get('sqlite_path','/')).resolve()!=state
                or Path(cfg.get('lancedb_path','/')).resolve()!=state/'vectors'):
            raise ScopeIsolationError('persisted run identity or configuration differs from the approved full run')
        approved=load_dataset(self._root/'datasets')
        by_id={source.entry.source_id:source.entry for source in approved.sources}
        reported=report.get('documents') or []
        if (len(reported)!=71 or {item.get('id') for item in reported}!=set(by_id)
                or any(item.get('sha256')!=by_id[item['id']].sha256 or item.get('category')!=by_id[item['id']].category for item in reported)
                or report.get('ingestion_order')!=[item['id'] for item in reported]):
            raise ScopeIsolationError('persisted source inventory differs from the approved manifest')
        database=state/f'cognee-compat-{run_id}'
        with sqlite3.connect(f'file:{database.as_posix()}?mode=ro',uri=True) as connection:
            datasets=connection.execute('SELECT id,name FROM datasets').fetchall()
            if len(datasets)!=1 or datasets[0][1]!=expected_dataset:
                raise ScopeIsolationError('persisted SQLite dataset is not isolated')
            for pipeline in ('indexing_pipeline','cognify_pipeline'):
                row=connection.execute('SELECT status FROM pipeline_runs WHERE pipeline_name=? ORDER BY created_at DESC LIMIT 1',(pipeline,)).fetchone()
                if row is None or row[0]!='DATASET_PROCESSING_COMPLETED':
                    raise ScopeIsolationError('persisted Cognee pipeline is incomplete')
        if not (state/'vectors').is_dir() or not (state/'.env').is_file():
            raise ScopeIsolationError('persisted Cognee state is incomplete')
        self._dataset_uuid=str(UUID(datasets[0][0]))
        self._dataset_name=expected_dataset
        self._report=report
        self._source_by_id=by_id
        import lancedb
        vector=lancedb.connect(str(state/'vectors'))
        if 'DocumentChunk_text' not in vector.table_names() or vector.open_table('DocumentChunk_text').count_rows()<71:
            raise ScopeIsolationError('persisted chunk vectors are incomplete')
        from neo4j import GraphDatabase
        with GraphDatabase.driver(self._settings.neo4j_uri,auth=(self._settings.neo4j_user,self._settings.neo4j_password.get_secret_value())) as driver:
            with driver.session(default_access_mode='READ') as session:
                row=session.run('MATCH (n:TextDocument) WHERE $id IN coalesce(n.source_dataset_ids,[]) RETURN count(n) AS count',id=self._dataset_uuid).single()
                if row is None or row['count']!=71:
                    raise ScopeIsolationError('persisted graph source coverage is incomplete')
                unrelated=session.run('MATCH (n) WHERE size(coalesce(n.source_dataset_ids,[]))>0 AND NOT $id IN n.source_dataset_ids RETURN count(n) AS count',id=self._dataset_uuid).single()['count']
                if unrelated:
                    raise ScopeIsolationError('dedicated full graph contains another scoped dataset')

    async def initialize(self, *, resume=False, existing=False):
        if self._ready: return
        started=perf_counter()
        if resume and existing: raise ValueError('choose one existing-run mode')
        if self._settings is None: raise ValueError('CogneeConfig is required')
        if self.config.backend_config.get('backend_access_control') is not False:
            raise ValueError('Cognee Neo4j Community requires explicitly disabled backend access control')
        state=self._root/'.cache/cognee-runs' / self.config.evaluation_run_id
        if existing:
            if not state.is_dir(): raise FileNotFoundError('Cognee run state is missing')
            self._verify_existing_run(state.resolve())
        elif resume:
            if not state.is_dir(): raise FileNotFoundError('Cognee run state is missing')
        else:
            state.mkdir(parents=True,exist_ok=False)
        self._state=state.resolve()
        self._settings.prepare_process(self._state,self.config.evaluation_run_id,
            vector_storage_path=self._state/'vectors',resume=resume or existing)
        import cognee
        if cognee.__version__ != self._settings.cognee_version: raise RuntimeError('Cognee version mismatch')
        from .bedrock_routing import apply_bounded_retry_policy
        from cognee.infrastructure.databases.vector.embeddings.get_embedding_engine import get_embedding_engine
        from cognee.infrastructure.llm.structured_output_framework.litellm_native.get_native_client import get_native_client
        engine=get_embedding_engine()
        native=get_native_client()
        apply_bounded_retry_policy(engine._embed_request,self._settings._embedding_route.stats)
        apply_bounded_retry_policy(native.acreate_structured_output,self._settings._embedding_route.stats,name='llm_retries')
        self._cognee=cognee
        self._ready=True
        self._existing=existing
        self.initialization_seconds=perf_counter()-started
    async def ingest(self, documents: Sequence[MemoryDocument], *, resume=False) -> IngestionResult:
        if not self._ready: raise ProviderStateError('Cognee provider is not initialized')
        docs=list(documents)
        if not docs or len({d.document_id for d in docs})!=len(docs): raise ValueError('documents must be nonempty with unique IDs')
        if any(not d.content.strip() or not d.source_uri or not d.category or not d.original_timestamp for d in docs): raise ValueError('documents require content, source, category and timestamp')
        started=perf_counter(); ids=[d.document_id for d in docs]
        if any(i in self._seen for i in ids): raise ValueError('document already submitted in this provider run')
        dataset=f'{self.config.dataset_id}-{self.config.evaluation_run_id}'
        try:
            if not resume:
                for index,d in enumerate(docs,1):
                    text=f"Source ID: {d.document_id}\nCategory: {d.category}\nRecorded at: {d.original_timestamp.isoformat()}\nSource URI: {d.source_uri}\nMetadata: {d.metadata or {}}\nSHA-256: {(d.metadata or {}).get('sha256','unknown')}\n\n{d.content}"
                    await self._cognee.add(text,dataset_name=dataset)
                    self._seen.add(d.document_id)
                    print(f'PROGRESS registration {index}/{len(docs)} elapsed={perf_counter()-started:.1f}s '
                          f'llm_requests={(self._request_stats or {}).get("llm_requests",0)} '
                          f'embedding_requests={(self._request_stats or {}).get("embedding_requests",0)}',flush=True)
            registration_seconds=perf_counter()-started
            print(f'PROGRESS cognify started elapsed={registration_seconds:.1f}s',flush=True)
            await self._cognee.cognify(datasets=dataset,extractor='llm',data_per_batch=1)
            processing_seconds=perf_counter()-started-registration_seconds
            print(f'PROGRESS cognify completed elapsed={perf_counter()-started:.1f}s '
                  f'llm_requests={(self._request_stats or {}).get("llm_requests",0)} '
                  f'embedding_requests={(self._request_stats or {}).get("embedding_requests",0)}',flush=True)
            vector_count,graph_documents=await self._verify_persistence(dataset,len(docs))
            duration=perf_counter()-started
            return IngestionResult(provider_name='cognee',document_ids=ids,status=IngestionStatus.SEARCHABLE,duration_seconds=duration,processed_count=len(ids),failed_count=0,searchable_duration_seconds=duration,token_usage=None,metadata={'dataset':dataset,'resumed':resume,'registration_seconds':registration_seconds,'knowledge_processing_seconds':processing_seconds,'persistence_verification_seconds':duration-registration_seconds-processing_seconds,'vector_count':vector_count,'graph_document_count':graph_documents,'token_usage':'see request metrics and Cognee pipeline report'})
        except Exception as e:
            return IngestionResult(provider_name='cognee',document_ids=ids,status=IngestionStatus.FAILED,duration_seconds=perf_counter()-started,processed_count=0,failed_count=len(ids),errors=[type(e).__name__])
    async def _verify_persistence(self,dataset,expected_documents):
        from cognee.infrastructure.databases.vector.get_vector_engine import get_vector_engine_async
        from cognee.modules.users.methods.get_default_user import get_default_user
        from cognee.modules.data.methods import get_authorized_existing_datasets
        from cognee.infrastructure.databases.graph.config import get_graph_context_config
        from cognee.infrastructure.databases.graph.get_graph_engine import create_graph_engine
        vector=await get_vector_engine_async()
        vector_count=0
        for name in await vector.get_collection_names():
            vector_count+=len(await vector.get_data_point_ids(name))
        if vector_count < expected_documents or await vector.get_stored_vector_size() != self._settings.embedding_dimensions:
            raise RuntimeError('Cognee vector persistence validation failed')
        user=await get_default_user()
        stored=await get_authorized_existing_datasets([dataset],'read',user,strict=True)
        graph=create_graph_engine(**get_graph_context_config())
        try:
            rows=await graph.query('MATCH (n:TextDocument) WHERE $id IN coalesce(n.source_dataset_ids, []) '
                                   'RETURN count(n) AS count',{'id':str(stored[0].id)})
        finally:
            await graph.close()
        graph_documents=rows[0]['count'] if rows else 0
        if graph_documents < expected_documents: raise RuntimeError('Cognee graph document persistence validation failed')
        return vector_count,graph_documents
    def _source_from_text(self,text):
        match=SOURCE_ID.search(text or '')
        if not match: return None
        source_id=match.group(1)
        entry=self._source_by_id.get(source_id)
        if entry is None: raise ScopeIsolationError('retrieved source is outside the approved run')
        uri_match=SOURCE_URI.search(text or '')
        uri=uri_match.group(1) if uri_match else None
        if uri and not uri.endswith('/'+entry.path.removeprefix('memory_sources/')):
            raise ScopeIsolationError('retrieved source URI differs from the approved manifest')
        if uri: self._source_uris[source_id]=uri
        return source_id

    def _source_reference(self,source_id):
        if source_id not in self._source_by_id: raise ScopeIsolationError('source is outside the approved run')
        return SourceReference(document_id=source_id,source_uri=self._source_uris.get(source_id))

    def _read_provenance(self):
        from neo4j import GraphDatabase
        mapping={}
        with GraphDatabase.driver(self._settings.neo4j_uri,auth=(self._settings.neo4j_user,self._settings.neo4j_password.get_secret_value())) as driver:
            with driver.session(default_access_mode='READ') as session:
                rows=session.run('MATCH (n:DocumentChunk) WHERE $id IN coalesce(n.source_dataset_ids,[]) RETURN n.id AS chunk_id,n.document_id AS document_id,n.text AS text',id=self._dataset_uuid)
                for row in rows:
                    source_id=self._source_from_text(row['text'])
                    if source_id and row['document_id']:
                        mapping[str(row['document_id'])]=source_id
                        if row['chunk_id']:self._chunk_uuid_to_id[str(row['chunk_id'])]=source_id
        if set(mapping.values())!=set(self._source_by_id):
            raise ScopeIsolationError('graph provenance does not cover the approved sources')
        self._document_uuid_to_id=mapping

    def _graph_edge_sources(self,edge_ids):
        from neo4j import GraphDatabase
        if not edge_ids: return {}
        with GraphDatabase.driver(self._settings.neo4j_uri,auth=(self._settings.neo4j_user,self._settings.neo4j_password.get_secret_value())) as driver:
            with driver.session(default_access_mode='READ') as session:
                rows=session.run('MATCH ()-[r]->() WHERE $id IN coalesce(r.source_dataset_ids,[]) AND r.edge_object_id IN $ids RETURN r.edge_object_id AS edge_id,r.source_ref_keys AS keys',id=self._dataset_uuid,ids=edge_ids)
                return {row['edge_id']:_source_ids_from_keys(row['keys'],self._document_uuid_to_id) for row in rows}

    @staticmethod
    def _capture_usage(kind,response,stats):
        usage=getattr(response,'usage',None)
        if usage is None:
            stats[f'{kind}_usage_unavailable']+=1
            return
        missing=False
        for name,attribute in (('input_tokens','prompt_tokens'),('output_tokens','completion_tokens')):
            value=getattr(usage,attribute,None)
            if isinstance(value,int): stats[f'{kind}_{name}']+=value
            else: missing=True
        if missing:stats[f'{kind}_usage_unavailable']+=1

    async def search(self,query,top_k,*,strategy=None):
        if not self._ready or not self._existing: raise ProviderStateError('open a completed Cognee run before searching')
        strategy=strategy or self._settings.retrieval_default_strategy
        if not isinstance(query,str) or not query.strip(): raise ValueError('query must be nonblank')
        if type(top_k) is not int or not 1<=top_k<=self._settings.retrieval_max_top_k:
            raise ValueError('top_k is outside the configured retrieval budget')
        if strategy not in NATIVE_STRATEGIES: raise ValueError('unsupported Cognee retrieval strategy')
        from cognee.modules.search.types import SearchType
        native_name,only_context=NATIVE_STRATEGIES[strategy]
        started=perf_counter()
        stats=Counter()
        route=self._settings._embedding_route
        before=dict(route.stats)
        self.last_search_metrics=None
        async with self._search_lock:
            import litellm
            original_completion=litellm.acompletion
            original_embedding=litellm.aembedding
            async def completion(*args,**kwargs):
                stats['llm_requests']+=1
                try: response=await original_completion(*args,**kwargs)
                except Exception:
                    stats['llm_failed_requests']+=1
                    raise
                self._capture_usage('llm',response,stats)
                return response
            async def embedding(*args,**kwargs):
                stats['embedding_requests']+=1
                try: response=await original_embedding(*args,**kwargs)
                except Exception:
                    stats['embedding_failed_requests']+=1
                    raise
                self._capture_usage('embedding',response,stats)
                return response
            litellm.acompletion=completion
            litellm.aembedding=embedding
            try:
                native=await self._cognee.search(query.strip(),query_type=getattr(SearchType,native_name),datasets=self._dataset_name,top_k=top_k,verbose=True,only_context=only_context,include_references=True)
                if not isinstance(native,list) or len(native)!=1 or not isinstance(native[0],dict):
                    raise ScopeIsolationError('Cognee returned an unexpected dataset result shape')
                payload=native[0]
                if payload.get('error'): raise ProviderError('Cognee search could not read the selected dataset')
                if strategy in ('chunks','chunks_lexical','summaries'):
                    if strategy=='summaries' and not self._document_uuid_to_id:
                        await asyncio.to_thread(self._read_provenance)
                    normalized=self._normalize_passages(payload,top_k,strategy)
                else:
                    if not self._document_uuid_to_id: await asyncio.to_thread(self._read_provenance)
                    normalized=await self._normalize_graph(payload,top_k,strategy)
            except asyncio.CancelledError:
                raise
            except (ValueError,ProviderError) as error:
                self.last_search_metrics={'provider':'cognee','run_id':self.config.evaluation_run_id,'query':query,'strategy':strategy,'requested_count':top_k,'duration_seconds':perf_counter()-started,'llm_requests':stats['llm_requests'],'embedding_requests':stats['embedding_requests'],'errors':[type(error).__name__]}
                raise
            except Exception as error:
                self.last_search_metrics={'provider':'cognee','run_id':self.config.evaluation_run_id,'query':query,'strategy':strategy,'requested_count':top_k,'duration_seconds':perf_counter()-started,'llm_requests':stats['llm_requests'],'embedding_requests':stats['embedding_requests'],'errors':[type(error).__name__]}
                raise ProviderError(f'Cognee retrieval failed ({type(error).__name__})') from None
            finally:
                litellm.acompletion=original_completion
                litellm.aembedding=original_embedding
        duration=perf_counter()-started
        pacing={name:round(route.stats[name]-before.get(name,0),3) for name in ('throttled','retries','waiting_seconds','retries_waiting_seconds','llm_retries','llm_retries_throttled','llm_retries_waiting_seconds')}
        usage_missing=stats['llm_usage_unavailable']+stats['embedding_usage_unavailable']
        llm_input=None if stats['llm_usage_unavailable'] else stats['llm_input_tokens']
        llm_output=None if stats['llm_usage_unavailable'] else stats['llm_output_tokens']
        embedding_input=None if stats['embedding_usage_unavailable'] else stats['embedding_input_tokens']
        input_total=None if llm_input is None or embedding_input is None else llm_input+embedding_input
        token_usage=TokenUsage(input_tokens=input_total,output_tokens=llm_output,total_tokens=(input_total+llm_output if input_total is not None and llm_output is not None else None))
        metrics={'provider':'cognee','run_id':self.config.evaluation_run_id,'query':query,'strategy':strategy,'requested_count':top_k,'actual_count':len(normalized['results']),'retrieval_latency_seconds':round(duration,6),'initialization_seconds':self.initialization_seconds,'llm_requests':stats['llm_requests'],'embedding_requests':stats['embedding_requests'],'llm_input_tokens':llm_input,'llm_output_tokens':llm_output,'embedding_input_tokens':embedding_input,'usage_unavailable_responses':usage_missing,'throttled_requests':pacing['throttled']+pacing['llm_retries_throttled'],'retries':pacing['retries']+pacing['llm_retries'],'request_pacing_wait_seconds':pacing['waiting_seconds'],'retry_wait_seconds':pacing['retries_waiting_seconds']+pacing['llm_retries_waiting_seconds'],'retrieved_source_ids':sorted({ref.document_id for result in normalized['results'] for ref in result.source_references or [] if ref.document_id}),'retrieved_context_chars':sum(len(result.content) for result in normalized['results']),'errors':[]}
        self.last_search_metrics=metrics
        return SearchResponse(query=query,provider_name='cognee',results=normalized['results'],duration_seconds=duration,token_usage=token_usage,native_metadata={**metrics,**normalized['metadata'],'native_search_type':native_name,'native_top_k':top_k,'application_context_limit_chars':self._settings.retrieval_max_context_chars,'native_score_available':any(item.score is not None for item in normalized['results']),'score_direction':'lower_is_better' if strategy in ('chunks','summaries','graph_context','graph_answer') else None})

    def _normalize_passages(self,payload,top_k,strategy):
        items=payload.get('text_result') or []
        if not isinstance(items,list): raise ProviderError('Cognee passage result has an unexpected shape')
        results=[];remaining=self._settings.retrieval_max_context_chars
        for item in items[:top_k]:
            if not isinstance(item,dict): raise ProviderError('Cognee passage item has an unexpected shape')
            text=item.get('text')
            if not isinstance(text,str): raise ProviderError('Cognee passage lacks text')
            source_id=self._source_from_text(text)
            document_uuid=item.get('document_id')
            if source_id and document_uuid:self._document_uuid_to_id[str(document_uuid)]=source_id
            if not source_id and document_uuid:source_id=self._document_uuid_to_id.get(str(document_uuid))
            if source_id is None and strategy=='summaries':
                source_id=self._chunk_uuid_to_id.get(str(item.get('source_chunk_id'))) or self._document_uuid_to_id.get(str(document_uuid))
            if strategy in ('chunks','chunks_lexical') and source_id is None:
                raise ScopeIsolationError('retrieved chunk lacks an approved source header')
            source_refs=[self._source_reference(source_id)] if source_id else None
            if remaining<=0:break
            shown=text[:remaining]
            remaining-=len(shown)
            raw_score=item.get('score')
            score=float(raw_score) if type(raw_score) in (int,float) else None
            entry=self._source_by_id.get(source_id) if source_id else None
            results.append(SearchResult(memory_id=str(item['id']) if item.get('id') else None,content=shown,score=score,rank=len(results)+1,source_references=source_refs,timestamp=entry.recorded_at if entry else None,metadata={'native_payload':_json_value({key:value for key,value in item.items() if key!='text'}),'native_content_chars':len(text),'content_truncated':len(shown)<len(text)}))
        return {'results':results,'metadata':{'native_result_count':len(items),'application_truncated':len(results)<len(items) or any(result.metadata['content_truncated'] for result in results),'generated_answer':None,'native_evidence':_json_value(payload.get('evidence') or [])}}

    async def _normalize_graph(self,payload,top_k,strategy):
        edges=payload.get('objects_result') or []
        if not isinstance(edges,list):raise ProviderError('Cognee graph result has an unexpected shape')
        edge_ids=[str(edge.attributes.get('edge_object_id')) for edge in edges[:top_k] if getattr(edge,'attributes',None) and edge.attributes.get('edge_object_id')]
        sources=await asyncio.to_thread(self._graph_edge_sources,edge_ids)
        if set(edge_ids)-set(sources):
            raise ScopeIsolationError('retrieved graph edge is outside the approved dataset')
        results=[];remaining=self._settings.retrieval_max_context_chars
        for edge in edges[:top_k]:
            attributes=getattr(edge,'attributes',{}) or {}
            node1=getattr(edge,'node1',None);node2=getattr(edge,'node2',None)
            if node1 is None or node2 is None:raise ProviderError('Cognee graph edge lacks endpoints')
            left=getattr(node1,'attributes',{}) or {};right=getattr(node2,'attributes',{}) or {}
            relationship=str(attributes.get('relationship_type') or attributes.get('relationship_name') or attributes.get('edge_text') or '')
            if not relationship:raise ProviderError('Cognee graph edge lacks relationship type')
            content=f"{left.get('name') or left.get('text') or node1.id} --{relationship}--> {right.get('name') or right.get('text') or node2.id}"
            if remaining<=0:break
            shown=content[:remaining];remaining-=len(shown)
            edge_id=str(attributes.get('edge_object_id')) if attributes.get('edge_object_id') else None
            source_ids=sources.get(edge_id,[])
            score=attributes.get('vector_distance')
            results.append(SearchResult(memory_id=edge_id,content=shown,score=float(score) if type(score) in (int,float) else None,rank=len(results)+1,source_references=[self._source_reference(source_id) for source_id in source_ids] or None,timestamp=self._source_by_id[source_ids[0]].recorded_at if len(source_ids)==1 else None,metadata={'source_node_id':str(node1.id),'target_node_id':str(node2.id),'relationship_type':relationship,'native_edge_properties':_json_value(attributes),'native_content_chars':len(content),'content_truncated':len(shown)<len(content)}))
        answer=payload.get('text_result') if strategy=='graph_answer' else None
        return {'results':results,'metadata':{'native_result_count':len(edges),'application_truncated':len(results)<len(edges) or any(result.metadata['content_truncated'] for result in results),'generated_answer':_json_value(answer),'native_evidence':_json_value(payload.get('evidence') or [])}}
    async def inspect(self):
        if not self._ready or not self._existing: raise ProviderStateError('open a completed Cognee run before inspection')
        return await asyncio.to_thread(self._inspect_graph)

    def _inspect_graph(self):
        from neo4j import GraphDatabase
        node_rows=[];edge_rows=[]
        with GraphDatabase.driver(self._settings.neo4j_uri,auth=(self._settings.neo4j_user,self._settings.neo4j_password.get_secret_value())) as driver:
            with driver.session(default_access_mode='READ') as session:
                for row in session.run('MATCH (n) WHERE $id IN coalesce(n.source_dataset_ids,[]) RETURN n AS node,labels(n) AS labels ORDER BY n.id',id=self._dataset_uuid):
                    node_rows.append((dict(row['node']),list(row['labels']),row['node'].element_id))
                for row in session.run('MATCH (a)-[r]->(b) WHERE $id IN coalesce(r.source_dataset_ids,[]) RETURN a.id AS source_id,b.id AS target_id,r AS edge,type(r) AS relationship_type ORDER BY r.edge_object_id',id=self._dataset_uuid):
                    edge_rows.append((str(row['source_id']),str(row['target_id']),dict(row['edge']),row['relationship_type'],row['edge'].element_id))
        if not node_rows:raise ScopeIsolationError('selected graph dataset is empty')
        mapping={};chunk_mapping={}
        for props,labels,_ in node_rows:
            if 'DocumentChunk' in labels:
                source_id=self._source_from_text(props.get('text'))
                if source_id and props.get('document_id'):
                    mapping[str(props['document_id'])]=source_id
                    if props.get('id'):chunk_mapping[str(props['id'])]=source_id
        if set(mapping.values())!=set(self._source_by_id):
            raise ScopeIsolationError('graph inspection lacks full source coverage')
        self._document_uuid_to_id=mapping
        self._chunk_uuid_to_id=chunk_mapping
        entities=[];id_labels={};node_types=Counter();source_coverage=set()
        for props,labels,element_id in node_rows:
            entity_id=str(props.get('id') or element_id)
            if entity_id in id_labels:raise ScopeIsolationError('selected graph contains duplicate node IDs')
            id_labels[entity_id]=labels
            native_type=str(props.get('type') or next((label for label in labels if label!='__Node__'),'unknown'))
            node_types[native_type]+=1
            source_ids=_source_ids_from_keys(props.get('source_ref_keys'),mapping)
            if 'DocumentChunk' in labels and props.get('document_id'):
                chunk_source=mapping.get(str(props['document_id']))
                if chunk_source and chunk_source not in source_ids:source_ids.append(chunk_source)
            source_ids=sorted(set(source_ids))
            source_coverage.update(source_ids)
            refs=[self._source_reference(source_id) for source_id in source_ids]
            name=props.get('name') or props.get('document_name')
            entities.append(GraphEntity(entity_id=entity_id,name=str(name) if name else None,labels=labels,timestamp=self._source_by_id[source_ids[0]].recorded_at if len(source_ids)==1 else None,source_references=refs or None,metadata={'native_type':native_type,'properties':_json_value(props),'source_document_ids':source_ids}))
        relationships=[];relationship_types=Counter();relationship_classes=Counter()
        for source_id,target_id,props,native_type,element_id in edge_rows:
            if source_id not in id_labels or target_id not in id_labels:
                raise ScopeIsolationError('scoped relationship has an endpoint outside the selected dataset')
            source_ids=_source_ids_from_keys(props.get('source_ref_keys'),mapping)
            source_coverage.update(source_ids)
            relationship_types[native_type]+=1
            if 'Entity' in id_labels[source_id] and 'Entity' in id_labels[target_id]:
                relationship_class='semantic_entity_relation'
            elif 'Entity' in id_labels[source_id] and 'Timestamp' in id_labels[target_id]:
                relationship_class='temporal_annotation'
            else:
                relationship_class='structural_or_provenance'
            relationship_classes[relationship_class]+=1
            relationships.append(GraphRelationship(relationship_id=str(props.get('edge_object_id') or element_id),source_entity_id=source_id,target_entity_id=target_id,relation_type=native_type,timestamp=self._source_by_id[source_ids[0]].recorded_at if len(source_ids)==1 else None,source_references=[self._source_reference(source_id) for source_id in source_ids] or None,metadata={'direction':'outgoing','classification':relationship_class,'properties':_json_value(props),'source_document_ids':source_ids}))
        summary={'run_id':self.config.evaluation_run_id,'dataset_id':self._dataset_uuid,'dataset_name':self._dataset_name,'total_nodes':len(entities),'total_relationships':len(relationships),'semantic_entity_count':node_types.get('Entity',0),'document_count':node_types.get('TextDocument',0),'chunk_count':node_types.get('DocumentChunk',0),'node_type_distribution':dict(sorted(node_types.items())),'relationship_type_distribution':dict(sorted(relationship_types.items())),'relationship_class_distribution':dict(sorted(relationship_classes.items())),'source_document_coverage':len(source_coverage),'source_document_ids':sorted(source_coverage)}
        return MemoryInspection(capabilities=ProviderCapabilities(graph_entities=True,graph_relationships=True,memory_metadata=True,source_references=True),entities=entities,relationships=relationships,memory_metadata=[summary],source_references=[self._source_reference(source_id) for source_id in sorted(source_coverage)])
    async def _reset_scope(self,scope):
        if not self._ready: raise ProviderStateError('Cognee provider is not initialized')
        return ResetResult(provider_name='cognee',scope=scope,status=ResetStatus.UNSUPPORTED,details='scoped reset disabled for shared Neo4j Community backend')
    async def health_check(self):
        t=perf_counter()
        try:
            from importlib.metadata import version
            ok=version('cognee')=='1.6.14'
            return HealthCheckResult(provider_name='cognee',status=HealthStatus.HEALTHY if ok else HealthStatus.DEGRADED,details='Cognee package version check',duration_seconds=perf_counter()-t)
        except Exception as e:
            return HealthCheckResult(provider_name='cognee',status=HealthStatus.UNAVAILABLE,details=type(e).__name__,duration_seconds=perf_counter()-t)
    async def close(self):
        self._ready=False
        self._cognee=None


def build_graph_export(inspection: MemoryInspection, *, entity_type=None,
                       relationship_type=None, entity_name=None,
                       max_nodes=None, max_edges=None):
    """Filter a scoped inspection for visualization while retaining full counts."""
    if not inspection.memory_metadata or inspection.entities is None or inspection.relationships is None:
        raise ValueError('graph inspection is unavailable')
    for value in (max_nodes,max_edges):
        if value is not None and (type(value) is not int or value<=0):
            raise ValueError('graph size limits must be positive integers')
    nodes=inspection.entities
    if entity_type:
        nodes=[node for node in nodes if node.metadata and node.metadata.get('native_type')==entity_type]
    if entity_name:
        needle=entity_name.casefold()
        nodes=[node for node in nodes if node.name and needle in node.name.casefold()]
    if max_nodes is not None:nodes=nodes[:max_nodes]
    displayed_ids={node.entity_id for node in nodes}
    edges=[edge for edge in inspection.relationships if edge.source_entity_id in displayed_ids and edge.target_entity_id in displayed_ids and (relationship_type is None or edge.relation_type==relationship_type)]
    if max_edges is not None:edges=edges[:max_edges]
    summary=inspection.memory_metadata[0]
    return {'run_id':summary['run_id'],'dataset_id':summary['dataset_id'],
            'nodes':[node.model_dump(mode='json') for node in nodes],
            'edges':[edge.model_dump(mode='json') for edge in edges],
            'node_types':sorted({node.metadata['native_type'] for node in nodes if node.metadata}),
            'relationship_types':sorted({edge.relation_type for edge in edges if edge.relation_type}),
            'source_references':[ref.model_dump(mode='json') for ref in inspection.source_references or []],
            'summary':summary,'displayed_counts':{'nodes':len(nodes),'edges':len(edges)},
            'filters':{'entity_type':entity_type,'relationship_type':relationship_type,'entity_name':entity_name,'max_nodes':max_nodes,'max_edges':max_edges},
            'exported_at':datetime.now().astimezone().isoformat()}
