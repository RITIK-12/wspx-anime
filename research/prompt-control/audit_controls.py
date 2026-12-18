"""Repeat the article's measurements on the paired neutral and anime controls.
Run with Python 3, NumPy, PyAV, SciPy and Pillow. Pass paths to the anime and
neutral original render directories as arguments if they differ from the defaults.
Outputs are saved next to this script. No video generation or model loading.
"""
import csv, json, sys
from pathlib import Path
import av
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p / "research/astra/transfer.py").exists())
SRC = ROOT / "research/astra"
sys.path.insert(0,str(SRC))
from transfer import digest, texture, match, local, read, HASHES

anime = ROOT / "videos/real5"
if not anime.is_dir():
    anime = ROOT.parent / "wspx-anime-archive/videos/real5"
folders = dict(zip(("anime","neutral"), map(Path,sys.argv[1:]) if len(sys.argv)==3 else [anime,ROOT/"videos/real5-natural"]))
old = {r["pair"]:r for r in csv.DictReader((SRC/"transfer.csv").open())}
changes = set(read(SRC/"weights.json")["4_to_5"])
rows, series, tracks, requests, summary = [], [], [], [], []
centers = [(290,328),(367,363),(620,359),(847,263),(886,370),(1027,165),(1027,273),(1028,420)]
shared = "pair input_sha256 engine height width frames fps steps guidance seed flow_shift boundary_ratio frames_out size_out".split()
for key in sorted(k for k in HASHES if HASHES[k]["suite"]=="real5"):
    boxes = {"frame":(0,0,1280,720)}
    if key.startswith("03-"):
        boxes.update(blossoms=(930,60,1250,372), lower_branch=(850,400,1210,616), water=(24,505,645,595), shore=(32,394,705,472))
    if key.startswith("01-"):
        boxes.update(distant_lane=(866,193,1025,500))
    reference = ROOT / "inputs/inputs" / (key+".png")
    photo = np.asarray(Image.open(reference).convert("RGB"),dtype="f")
    original = photo.mean(2)
    records, measures = {},{}
    for condition,folder in folders.items():
        assert digest(folder/"inputs"/reference.name)==digest(reference)==HASHES[key]["input_hash"]
        prompt = (ROOT/"inputs"/("natural" if condition=="neutral" else "inputs")/(key+".txt")).read_text().strip()
        negative = (ROOT/("negative-prompt-neutral.txt" if condition=="neutral" else "negative-prompt.txt")).read_text().strip()
        if condition=="anime":
            first = prompt.split(". ",2)[-1].replace("detailed painted anime background","detailed background")
            anti = negative
        else:
            assert first==prompt
            assert anti=="photorealistic, photograph, real photo, 3D render, CGI, realistic skin texture, "+negative
        for tag in ("base","fe9dbfa"):
            path=folder/f"{key}-{tag}.mp4"
            d=read(path.with_suffix(".json"))
            sha=digest(path)
            assert d["pair"]==key and d["input_sha256"]==digest(reference)
            assert d["prompt"].strip()==prompt and d["negative_prompt"].strip()==negative
            assert set(d["changed_vae_tensors"])==(changes if tag!="base" else set())
            if condition=="anime":
                assert sha==HASHES[key][tag+"_hash"]
            else:
                assert all(d[k]==records["anime",tag][k] for k in ("vae_sha256","model","changed_vae_tensors"))
            records[condition,tag]=d
            baseline=records["anime","base"]
            assert all(d[k]==baseline[k] for k in shared)
            assert (d["seed"],d["steps"],d["guidance"],d["height"],d["width"],d["frames"],d["fps"])==(0,40,3.5,720,1280,81,16)
            requests.append(dict(**d,video_sha256=sha))
            prev=None
            diffs=[]
            values={name:[] for name in boxes}
            with av.open(str(path)) as reader:
                assert reader.streams.video[0].average_rate == 16
                for t,fr in enumerate(reader.decode(video=0)):
                    z=fr.to_ndarray(format="rgb24")
                    assert z.shape==(720,1280,3)
                    if prev is not None:
                        diffs.append(np.abs(z.astype("i2")-prev).mean())
                    prev=z
                    if t%4: continue
                    m=z.mean(2,dtype="f")
                    if t==0:
                        initial=m
                        mae=float(np.abs(z-photo).mean())
                        corr=float(np.corrcoef(original.ravel(),m.ravel())[0,1])
                    for name,box in boxes.items():
                        roi=local(m,box)
                        f,c=texture(roi)
                        values[name].append(c)
                        series.append(dict(scene=key,condition=condition,model=tag,frame=t,region=name,box=" ".join(map(str,box)),contrast=round(c,5),fine=round(f,5),mean=round(float(roi.mean()),5)))
                    if t==80 and key.startswith("04-"):
                        for x,y in centers:
                            dx,dy,ncc=match(initial,m,x,y)
                            tracks.append(dict(scene=key,condition=condition,model=tag,x=x,y=y,dx=dx,dy=dy,ncc=ncc))
            assert len(diffs)==80
            for name,cs in values.items():
                measures[condition,tag,name]=(cs[0],float(np.median(cs[10:])))
            c0,clate=measures[condition,tag,"frame"]
            if condition=="anime":
                assert abs(float(old[key][tag+"_late_contrast"])-clate)<.001
                assert abs(float(old[key][tag+"_first_contrast"])-c0)<.001
                assert abs(float(HASHES[key][tag+"_all"])-float(np.mean(diffs)))<.001
            rows.append(dict(scene=key,condition=condition,model=tag,first_contrast=round(c0,5),late_contrast=round(clate,5),first_rgb_mae=round(mae,4),first_gray_corr=round(corr,5),mean_adjacent_rgb_mae=round(float(np.mean(diffs)),4),identical_neighbors=int(np.sum(np.array(diffs)==0))))
    for name in boxes:
        entry = dict(scene=key,region=name)
        for condition in folders:
            for n,i in [("first",0),("late",1)]:
                b,e=[measures[condition,tag,name][i] for tag in ["base","fe9dbfa"]]
                entry[f"{condition}_{n}_base"]=round(b,4)
                entry[f"{condition}_{n}_edit"]=round(e,4)
                entry[f"{condition}_{n}_ratio"]=round(e/b,5)
        summary.append(entry)
        print(key,name,*[f"{k}={v}" for k,v in entry.items() if k.endswith("ratio")],flush=True)
assert len(rows)==20
for file,data in [("clip_measures",rows),("contrast_curves",series),("burano_tracks",tracks),("contrast_summary",summary)]:
    with (OUT/(file+".csv")).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
(OUT/"requests_with_checksums.json").write_text(json.dumps(requests,indent=2)+"\n")
neutral=[r for r in requests if r["suite"]=="real5-natural"]
render_s=sum(r["render_s"] for r in neutral)
loads={r["model"]:r["load_s"] for r in neutral}
h=(render_s+sum(loads.values()))/3600
print(f"New render seconds {render_s:.1f} + load seconds {sum(loads.values()):.1f}. Measured GPU hours {h:.5f}. Including original scope {h+read(SRC/'usage.json')['development_plus_final_pairs_H100_hours']:.5f}")


# Supplemental brightness check on the regions already used in the article.
intensity_rows=[]
for row in summary:
    for tag in ["base","fe9dbfa"]:
        vals={}
        for cond in ["neutral","anime"]:
            sample=[r for r in series if r["scene"]==row["scene"] and r["region"]==row["region"] and r["condition"]==cond and r["model"]==tag and r["frame"]>=40]
            assert len(sample)==11
            vals[cond]=float(np.median([float(d["contrast"])/float(d["mean"]) for d in sample]))
        intensity_rows.append(dict(scene=row["scene"],region=row["region"],model=tag,neutral=round(vals["neutral"],6),anime=round(vals["anime"],6),anime_over_neutral=round(vals["anime"]/vals["neutral"],6)))
with (OUT/"brightness_check.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=list(intensity_rows[0]))
    w.writeheader()
    w.writerows(intensity_rows)
