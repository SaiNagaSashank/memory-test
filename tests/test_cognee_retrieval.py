import asyncio
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.providers.base import ProviderStateError, ScopeIsolationError
from src.providers.cognee_provider import CogneeProvider
from src.providers.models import ProviderConfig


def provider():
    settings=SimpleNamespace(retrieval_max_top_k=5,retrieval_max_context_chars=1000,
                             _embedding_route=SimpleNamespace(stats=Counter()))
    config=ProviderConfig(provider_name='cognee',evaluation_run_id='unit-run',
                          dataset_id='novacart-full',namespace='cognee',
                          backend_config={'backend_access_control':False})
    result=CogneeProvider(config,settings)
    result._ready=True;result._existing=True
    recorded=datetime(2026,1,9,tzinfo=timezone.utc)
    result._source_by_id={'CONV-04':SimpleNamespace(recorded_at=recorded,
                                                    path='memory_sources/conversations/conv-04.md')}
    result._dataset_name='novacart-full-unit-run'
    result._dataset_uuid='00000000-0000-0000-0000-000000000001'
    return result


def test_chunk_normalization_preserves_native_score_rank_and_source():
    p=provider()
    text='Source ID: CONV-04\nSource URI: s3://novacart-sources/conversations/conv-04.md\nThe replay queue is maple-replay.'
    payload={'text_result':[{'id':'chunk-1','document_id':'doc-1','text':text,'score':0.12},
                            {'id':'chunk-2','document_id':'doc-1','text':text,'score':0.31}]}
    normalized=p._normalize_passages(payload,2,'chunks')
    first,second=normalized['results']
    assert [first.rank,second.rank]==[1,2]
    assert [first.score,second.score]==[0.12,0.31]
    assert first.source_references[0].document_id=='CONV-04'
    assert first.source_references[0].source_uri=='s3://novacart-sources/conversations/conv-04.md'
    assert first.timestamp==p._source_by_id['CONV-04'].recorded_at
    assert normalized['metadata']['native_result_count']==2


def test_context_budget_and_empty_results_are_explicit():
    p=provider();p._settings.retrieval_max_context_chars=12
    text='Source ID: CONV-04\nSource URI: s3://novacart-sources/conversations/conv-04.md\nextra'
    result=p._normalize_passages({'text_result':[{'id':'one','text':text}]},5,'chunks')
    assert result['results'][0].metadata['content_truncated'] is True
    assert result['metadata']['application_truncated'] is True
    assert p._normalize_passages({'text_result':[]},5,'chunks')['results']==[]


def test_lexical_rank_is_preserved_without_inventing_a_score():
    p=provider()
    text='Source ID: CONV-04\nSource URI: s3://novacart-sources/conversations/conv-04.md\nmaple-replay'
    result=p._normalize_passages({'text_result':[{'id':'one','text':text},
                                                  {'id':'two','text':text}]},2,'chunks_lexical')
    assert [item.rank for item in result['results']]==[1,2]
    assert [item.score for item in result['results']]==[None,None]


def test_rejects_unapproved_or_untraceable_chunk():
    p=provider()
    with pytest.raises(ScopeIsolationError):
        p._normalize_passages({'text_result':[{'text':'Source ID: BUG-99\nSource URI: s3://x/bugs/bug-99.md'}]},1,'chunks')
    with pytest.raises(ScopeIsolationError):
        p._normalize_passages({'text_result':[{'text':'no source header'}]},1,'chunks')


def test_strategy_query_and_top_k_validation():
    p=provider()
    for query,top_k,strategy in [(' ',1,'chunks'),('query',0,'chunks'),('query',True,'chunks'),
                                  ('query',6,'chunks'),('query',1,'invented')]:
        with pytest.raises(ValueError):
            asyncio.run(p.search(query,top_k,strategy=strategy))
    p._existing=False
    with pytest.raises(ProviderStateError):
        asyncio.run(p.search('query',1))


def test_graph_normalization_separates_answer_and_preserves_edge(monkeypatch):
    p=provider();p._document_uuid_to_id={'doc-1':'CONV-04'}
    edge=SimpleNamespace(
        node1=SimpleNamespace(id='entity-a',attributes={'name':'Order Service'}),
        node2=SimpleNamespace(id='entity-b',attributes={'name':'Payment Service'}),
        attributes={'edge_object_id':'edge-1','relationship_type':'invokes','vector_distance':0.4},
    )
    monkeypatch.setattr(p,'_graph_edge_sources',lambda ids:{'edge-1':['CONV-04']})
    result=asyncio.run(p._normalize_graph({'objects_result':[edge],
                                          'text_result':['A generated answer.'],
                                          'evidence':[{'kind':'graph_edge','artifact_id':'edge-1'}]},1,'graph_answer'))
    assert result['results'][0].score==0.4
    assert result['results'][0].source_references[0].document_id=='CONV-04'
    assert 'generated answer' not in result['results'][0].content
    assert result['metadata']['generated_answer']==['A generated answer.']
    assert result['metadata']['native_evidence'][0]['artifact_id']=='edge-1'


def test_token_usage_unavailable_is_distinct_from_zero():
    stats=Counter()
    CogneeProvider._capture_usage('embedding',SimpleNamespace(usage=None),stats)
    assert stats['embedding_usage_unavailable']==1
    CogneeProvider._capture_usage('llm',SimpleNamespace(usage=SimpleNamespace(prompt_tokens=12,completion_tokens=3)),stats)
    assert stats['llm_input_tokens']==12 and stats['llm_output_tokens']==3


def test_completed_run_rejects_wrong_graph_before_opening_storage(tmp_path):
    p=provider();p._root=tmp_path
    p._settings.neo4j_uri='bolt://127.0.0.1:7687'
    with pytest.raises(ScopeIsolationError):
        p._verify_existing_run(tmp_path/'missing')


def test_completed_run_rejects_invalid_report_before_config_or_storage(tmp_path):
    path=tmp_path/'results'/'cognee-final-bad-run.json'
    path.parent.mkdir()
    path.write_text(json.dumps({'run_id':'bad-run','status':'failed','dataset_id':'novacart-full',
                                'configuration':{'neo4j_uri':'bolt://127.0.0.1:7689'}}),encoding='utf-8')
    with pytest.raises(ScopeIsolationError):
        asyncio.run(CogneeProvider.open_existing_run('bad-run',root=tmp_path))
    with pytest.raises(ValueError):
        asyncio.run(CogneeProvider.open_existing_run('../unsafe',root=tmp_path))


@pytest.mark.skipif(os.getenv('RUN_COGNEE_INTEGRATION')!='1',reason='set RUN_COGNEE_INTEGRATION=1 for live retrieval')
def test_live_full_run_retrieval_and_graph_inspection():
    from src.providers.cognee_provider import build_graph_export
    async def check():
        p=await CogneeProvider.open_existing_run('cognee-full-20261217-f3bfc712')
        try:
            cases=[
                ('What is the inventory replay queue named?', 'CONV-04'),
                ('How does Order Service use Inventory Service and its Redis reservation lock?', 'ADR-03'),
                ('Does Maple Stationery maple-stock integrate with NovaCart?', 'DIST-04'),
                ('What was the approved fix for retrying permanent payment declines?', 'BUG-02'),
                ('What changed in the inventory reservation expiry on April 8?', 'UPD-08'),
            ]
            observations=[]
            for query,expected in cases:
                response=await p.search(query,5)
                source_ids={ref.document_id for item in response.results for ref in item.source_references or []}
                assert expected in source_ids, (query,source_ids)
                assert response.native_metadata['retrieval_latency_seconds']>0
                assert response.native_metadata['embedding_requests']>=1
                observations.append({'query':query,'expected_source_id':expected,
                                     'retrieved_source_ids':sorted(source_ids),
                                     'latency_seconds':response.duration_seconds,
                                     'token_usage':response.token_usage.model_dump(mode='json')})
            graph=await p.inspect()
            summary=graph.memory_metadata[0]
            assert summary['source_document_coverage']==71
            assert summary['total_nodes']==389 and summary['total_relationships']==676
            export=build_graph_export(graph,max_nodes=30,max_edges=40)
            ids={node['entity_id'] for node in export['nodes']}
            assert all(edge['source_entity_id'] in ids and edge['target_entity_id'] in ids for edge in export['edges'])
            output=Path('results/cognee-retrieval-smoke.json')
            output.write_text(json.dumps({'run_id':p.config.evaluation_run_id,
                                          'observations':observations,'graph_summary':summary},indent=2),encoding='utf-8')
        finally:
            await p.close()
    asyncio.run(check())
