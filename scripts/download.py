"""Download original records using current API-provided model URLs."""
import json
import urllib.request
from pathlib import Path


def download(accessions=('Q8TCS8', 'Q965N3'), cache_dir='structures'):
    root = Path(cache_dir)
    root.mkdir(exist_ok=True, parents=True)
    for accession in accessions:
        for suffix, url in [
            ('uniprot', f'https://rest.uniprot.org/uniprotkb/{accession}.json'),
            ('alphafold', f'https://alphafold.ebi.ac.uk/api/prediction/{accession}'),
        ]:
            path = root / f'{accession}_{suffix}.json'
            if not path.exists():
                with urllib.request.urlopen(url, timeout=90) as response:
                    path.write_bytes(response.read())
        records = json.loads((root / f'{accession}_alphafold.json').read_text())
        models = [m for m in records if m.get('uniprotStart') == 1]
        if not models:
            raise ValueError(f'No full-length model starting at residue 1 for {accession}')
        model = max(models, key=lambda m: m.get('latestVersion', 0))
        target = root / f'{accession}.pdb'
        if not target.exists():
            with urllib.request.urlopen(model['pdbUrl'], timeout=90) as response:
                target.write_bytes(response.read())
        print(accession, model.get('entryId'), target)


if __name__ == '__main__':
    download()
