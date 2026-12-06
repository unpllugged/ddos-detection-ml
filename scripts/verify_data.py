from pathlib import Path
import hashlib,json

def verify(root):
    root=Path(root); m=json.loads((root/'checksums.json').read_text()); b=(root/m['file']).read_bytes()
    assert len(b)==m['size'], 'Data size mismatch'
    assert hashlib.md5(b).hexdigest()==m['md5'], 'MD5 mismatch'
    assert hashlib.sha256(b).hexdigest()==m['sha256'], 'SHA256 mismatch'
    return m
if __name__=='__main__':
    print(json.dumps(verify(Path(__file__).resolve().parents[1]/'data'),indent=2))
