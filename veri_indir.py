import urllib.request
from pathlib import Path

ADRES = "https://raw.githubusercontent.com/google-deepmind/xquad/master/xquad.tr.json"

if __name__ == "__main__":
    hedef = Path(__file__).parent / "data" / "xquad.tr.json"
    hedef.parent.mkdir(exist_ok=True)
    urllib.request.urlretrieve(ADRES, hedef)
    print(hedef, hedef.stat().st_size, "bayt")
