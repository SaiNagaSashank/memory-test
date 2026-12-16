"""Write the ignored SeaweedFS credential file from the existing environment."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv


def main():
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / '.env')
    load_dotenv(root / '.env.setup')
    access = os.environ['S3_ACCESS_KEY_ID']
    secret = os.environ['S3_SECRET_ACCESS_KEY']
    if not access or not secret or 'replace-with' in access + secret:
        raise ValueError('Set real local S3 credentials before configuring SeaweedFS')
    config = {'identities': [{'name': 'evaluation-local', 'credentials': [
        {'accessKey': access, 'secretKey': secret}],
        'actions': ['Admin', 'Read', 'Write', 'List', 'Tagging']}]}
    target = root / 'infrastructure' / 's3.json'
    with target.open('x', encoding='utf-8') as output:
        json.dump(config, output)
    print('Created ignored infrastructure/s3.json; existing files are never overwritten.')


if __name__ == '__main__':
    main()
