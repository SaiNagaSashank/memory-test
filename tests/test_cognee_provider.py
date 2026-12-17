import asyncio
from datetime import datetime, timezone
from unittest.mock import AsyncMock
import pytest
from src.providers.cognee_provider import CogneeProvider
from src.providers.models import MemoryDocument, ProviderConfig, IngestionStatus

class Settings:
    cognee_version='1.6.14'
    vector_storage_directory='.cache/cognee-vectors'
    def prepare_process(self,*a,**kw): pass

def cfg(): return ProviderConfig(provider_name='cognee',evaluation_run_id='unit-run',dataset_id='unit-data',namespace='cognee',backend_config={'backend_access_control':False})
def doc(i='a'): return MemoryDocument(document_id=i,content='A synthetic source.',source_uri='s3://bucket/a',category='architecture',original_timestamp=datetime.now(timezone.utc),metadata={'sha256':'a'*64})

def test_validation_and_registry():
    p=CogneeProvider(cfg(),Settings());p._ready=True
    with pytest.raises(ValueError): asyncio.run(p.ingest([]))

def test_ingest_waits_for_cognify(monkeypatch):
    class Fake:
        __version__='1.6.14'
        add=AsyncMock(return_value=['item'])
        cognify=AsyncMock(return_value=None)
    f=Fake(); p=CogneeProvider(cfg(),Settings()); p._ready=True;p._cognee=f
    p._verify_persistence=AsyncMock(return_value=(1,1))
    r=asyncio.run(p.ingest([doc()]))
    assert r.status==IngestionStatus.SEARCHABLE and r.processed_count==1 and r.token_usage is None
    f.cognify.assert_awaited_once()
    with pytest.raises(ValueError): asyncio.run(p.ingest([doc()]))

def test_resume_reuses_registered_documents_without_adding_them():
    class Fake:
        add=AsyncMock()
        cognify=AsyncMock()
    fake=Fake(); provider=CogneeProvider(cfg(),Settings())
    provider._ready=True; provider._cognee=fake
    provider._verify_persistence=AsyncMock(return_value=(2,1))
    result=asyncio.run(provider.ingest([doc()],resume=True))
    assert result.status==IngestionStatus.SEARCHABLE
    assert result.metadata['resumed'] is True
    fake.add.assert_not_awaited()
    fake.cognify.assert_awaited_once_with(datasets='unit-data-unit-run',extractor='llm',data_per_batch=1)

