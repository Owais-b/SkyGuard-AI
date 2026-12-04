"""Print dataset counts and validate YOLO label formatting/class IDs."""
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent
for split in ("train","valid","test"):
    print(f"Classification {split}:")
    for cls in ("bird","drone"):
        folder=ROOT/"data"/"classification"/split/cls
        print(f"  {cls}: {len(list(folder.glob('*.jpg')))}")
print("\\nDetection:")
for split in ("train","valid","test"):
    images=list((ROOT/"data"/"detection"/split/"images").glob("*"))
    labels=list((ROOT/"data"/"detection"/split/"labels").glob("*.txt"))
    print(f"  {split}: {len(images)} images, {len(labels)} labels")
counts=Counter(); invalid=[]
for split in ("train","valid","test"):
    for path in (ROOT/"data"/"detection"/split/"labels").glob("*.txt"):
        for line_no,line in enumerate(path.read_text(errors="ignore").splitlines(),1):
            p=line.split()
            if not p: continue
            if len(p)!=5 or p[0] not in {"0","1"}:
                invalid.append((str(path),line_no,line)); continue
            try:
                vals=list(map(float,p[1:]))
                if any(v<0 or v>1 for v in vals) or vals[2]<=0 or vals[3]<=0:
                    invalid.append((str(path),line_no,line))
            except ValueError: invalid.append((str(path),line_no,line))
            counts[p[0]]+=1
print("YOLO class ID counts:",dict(counts))
print("Invalid label rows:",len(invalid))
if invalid: print("First invalid row:",invalid[0])
