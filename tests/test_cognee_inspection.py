import asyncio

import pytest

from src.providers.cognee_provider import build_graph_export
from src.providers.models import (GraphEntity,GraphRelationship,MemoryInspection,
                                  ProviderCapabilities,SourceReference,ResetStatus,ProviderConfig)
from src.providers.cognee_provider import CogneeProvider


def inspection():
    source=SourceReference(document_id='CONV-04',source_uri='s3://novacart-sources/conversations/conv-04.md')
    return MemoryInspection(
        capabilities=ProviderCapabilities(graph_entities=True,graph_relationships=True,
                                          memory_metadata=True,source_references=True),
        entities=[GraphEntity(entity_id='a',name='Order Service',labels=['Entity'],
                              source_references=[source],metadata={'native_type':'Entity','properties':{'name':'Order Service'}}),
                  GraphEntity(entity_id='b',name='Payment Service',labels=['Entity'],
                              source_references=[source],metadata={'native_type':'Entity','properties':{'name':'Payment Service'}})],
        relationships=[GraphRelationship(relationship_id='edge-1',source_entity_id='a',
                                         target_entity_id='b',relation_type='invokes',
                                         source_references=[source],metadata={'classification':'semantic_entity_relation','direction':'outgoing'})],
        memory_metadata=[{'run_id':'unit-run','dataset_id':'dataset-1','total_nodes':2,
                          'total_relationships':1,'semantic_entity_count':2,
                          'relationship_class_distribution':{'semantic_entity_relation':1}}],
        source_references=[source],
    )


def test_graph_export_has_valid_edge_endpoints_and_full_counts():
    full=build_graph_export(inspection())
    assert full['displayed_counts']=={'nodes':2,'edges':1}
    assert full['edges'][0]['source_entity_id']=='a'
    assert full['summary']['total_nodes']==2
    assert full['source_references'][0]['document_id']=='CONV-04'


def test_graph_export_filters_do_not_misstate_complete_graph():
    filtered=build_graph_export(inspection(),entity_name='Order',max_nodes=1,
                                relationship_type='invokes')
    assert filtered['displayed_counts']=={'nodes':1,'edges':0}
    assert filtered['summary']['total_relationships']==1
    assert filtered['node_types']==['Entity']
    with pytest.raises(ValueError):build_graph_export(inspection(),max_edges=0)


def test_safe_reset_remains_unsupported():
    config=ProviderConfig(provider_name='cognee',evaluation_run_id='unit-run',
                          dataset_id='unit-data',namespace='cognee',
                          backend_config={'backend_access_control':False})
    p=CogneeProvider(config)
    p._ready=True
    result=asyncio.run(p.reset())
    assert result.status==ResetStatus.UNSUPPORTED
    assert result.deleted_count is None
