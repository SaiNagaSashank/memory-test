"""Ingest manifest-verified SeaweedFS sources through Cognee."""
import argparse, asyncio, json, sys
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from uuid import uuid4
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.storage import ArtifactManager,SeaweedFSClient,StorageConfig,load_dataset
from src.providers import ProviderConfig,MemoryScope
from src.providers.cognee_config import load_cognee_config
from src.providers.cognee_provider import CogneeProvider
from src.providers.registry import provider_registry
from src.providers.cognee_registration import CogneeProvider

async def run(args):
    dataset=load_dataset(ROOT/'datasets'); storage=SeaweedFSClient(StorageConfig.from_env(ROOT)); manager=ArtifactManager(storage)
    try:
        selected=[s for s in dataset.sources if not args.pilot or s.entry.category=='architecture']
        docs=[]; retrieval=0.0
        for source in sorted(selected,key=lambda s:(s.entry.recorded_at,s.entry.source_id)):
            t=perf_counter(); doc=manager.get_source_document(dataset,source.entry.source_id); retrieval+=perf_counter()-t
            if sha256(doc.content.encode()).hexdigest()!=source.entry.sha256: raise ValueError('source hash mismatch')
            docs.append(doc)
        scope=MemoryScope(evaluation_run_id=args.run_id,dataset_id=('novacart-pilot' if args.pilot else 'novacart-full'),namespace='cognee')
        config=ProviderConfig(provider_name='cognee',**scope.model_dump(),backend_config={'backend_access_control':False})
        existing_artifacts=manager.list_artifacts('cognee',args.run_id)
        if args.resume:
            previous_path=ROOT/'results'/f'cognee-{args.run_id}.json'
            if not previous_path.is_file(): raise FileNotFoundError('original ingestion report is missing')
            previous=json.loads(previous_path.read_text(encoding='utf-8'))
            if (previous.get('status')!='failed' or previous.get('dataset_id')!=scope.dataset_id
                    or previous.get('ingestion_order')!=[d.document_id for d in docs]):
                raise ValueError('resume requires a matching failed run with the same source order')
        elif existing_artifacts: raise ValueError('run ID already has artifacts; refusing duplicate ingestion')
        provider=CogneeProvider(config,load_cognee_config(ROOT))
        await provider.initialize(resume=args.resume)
        import litellm
        request_stats=Counter()
        provider._request_stats=request_stats
        original_completion=litellm.acompletion
        original_embedding=litellm.aembedding
        def capture_usage(kind,response):
            usage=getattr(response,'usage',None)
            if usage is None:
                request_stats[f'{kind}_usage_unavailable']+=1
                return
            for field,attribute in (('input_tokens','prompt_tokens'),('output_tokens','completion_tokens'),('total_tokens','total_tokens')):
                value=getattr(usage,attribute,None)
                if isinstance(value,int): request_stats[f'{kind}_{field}']+=value
        async def measured_completion(*call_args,**call_kwargs):
            request_stats['llm_requests']+=1
            try:
                response=await original_completion(*call_args,**call_kwargs)
            except Exception:
                request_stats['llm_failed_requests']+=1
                raise
            capture_usage('llm',response)
            return response
        async def measured_embedding(*call_args,**call_kwargs):
            request_stats['embedding_requests']+=1
            try:
                response=await original_embedding(*call_args,**call_kwargs)
            except Exception:
                request_stats['embedding_failed_requests']+=1
                raise
            capture_usage('embedding',response)
            return response
        litellm.acompletion=measured_completion
        litellm.aembedding=measured_embedding
        report={'provider':'cognee','run_id':args.run_id,'dataset_id':scope.dataset_id,'documents':[{'id':d.document_id,'category':d.category,'timestamp':d.original_timestamp.isoformat(),'sha256':d.metadata['sha256']} for d in docs],'document_count':len(docs),'content_bytes':sum(len(d.content.encode()) for d in docs),'seaweedfs_retrieval_seconds':retrieval,'started_at':datetime.now(timezone.utc).isoformat(),'token_usage':'unknown',
                'ingestion_order':[d.document_id for d in docs],
                'batching_strategy':'one document per Cognee add, in manifest timestamp then source ID order; one cognify call after all adds; cognify data_per_batch=1',
                'resumed':args.resume,
                'configuration':{'cognee_version':provider._settings.cognee_version,'llm_model':provider._settings.llm_model,'llm_region':provider._settings.llm_region,'embedding_model':provider._settings.embedding_model,'embedding_region':provider._settings.embedding_region,'embedding_dimensions':provider._settings.embedding_dimensions,'sqlite_path':str(provider._state),'lancedb_path':str(provider._state/'vectors'),'neo4j_uri':provider._settings.neo4j_uri,'llm_concurrency':1,'embedding_concurrency':1,'embedding_batch_size':1,'max_retries':5,'initial_retry_delay_seconds':2,'max_retry_delay_seconds':60,'embedding_pacing_seconds':2}}
        if args.verify_only:
            report['verify_only']='Cognee retrieval verification is intentionally unavailable until Step 4.3.3'
            return 2
        try:
            result=await provider.ingest(docs,resume=args.resume)
        finally:
            litellm.acompletion=original_completion
            litellm.aembedding=original_embedding
        route=provider._settings._embedding_route
        report['request_metrics']={
            **dict(request_stats),
            'embedding_throttled':route.stats['throttled'],
            'embedding_retries':route.stats['retries'],
            'embedding_pacing_wait_seconds':round(route.stats['waiting_seconds'],3),
            'embedding_retry_wait_seconds':round(route.stats['retries_waiting_seconds'],3),
            'llm_retries':route.stats['llm_retries'],
            'llm_throttled':route.stats['llm_retries_throttled'],
            'llm_retry_wait_seconds':round(route.stats['llm_retries_waiting_seconds'],3),
        }
        report['token_usage']={
            'source':'observed LiteLLM response usage for this process',
            'llm_input_tokens':request_stats['llm_input_tokens'],
            'llm_output_tokens':request_stats['llm_output_tokens'],
            'embedding_input_tokens':request_stats['embedding_input_tokens'],
            'usage_unavailable_responses':request_stats['llm_usage_unavailable']+request_stats['embedding_usage_unavailable'],
        }
        report['seaweedfs_retrieval_seconds']=retrieval; report['ingestion']=result.model_dump(mode='json'); report['status']=result.status.value
        raw=json.dumps(report,indent=2).encode(); (ROOT/'results').mkdir(exist_ok=True)
        report_name=f'cognee-{"recovery-" if args.resume else ""}{args.run_id}.json'
        artifact_name='recovery-report.json' if args.resume else 'ingestion-report.json'
        (ROOT/'results'/report_name).write_bytes(raw)
        manager.store_artifact('cognee',args.run_id,artifact_name,raw,content_type='application/json')
        print(json.dumps(report,indent=2)); await provider.close()
        return 0 if result.status.value=='searchable' else 1
    finally: storage.close()

def main():
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--pilot',action='store_true'); g.add_argument('--full',action='store_true'); p.add_argument('--run-id',required=True); p.add_argument('--verify-only',action='store_true'); p.add_argument('--resume',action='store_true'); a=p.parse_args(); return asyncio.run(run(a))
if __name__=='__main__': raise SystemExit(main())
