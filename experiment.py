import argparse, collections, hashlib, json, random, time, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import yaml

p=argparse.ArgumentParser()
p.add_argument('stage',choices=['prepare','train','evaluate','demo'])
p.add_argument('--device',default='cpu');p.add_argument('--epochs',type=int,default=8)
p.add_argument('--imgsz',type=int,default=512);p.add_argument('--batch',type=int,default=8)
p.add_argument('--train-size',type=int,default=320);p.add_argument('--val-size',type=int,default=80);p.add_argument('--test-size',type=int,default=120)
p.add_argument('--seed',type=int,default=375);p.add_argument('--source');p.add_argument('--seconds',type=float,default=18)
a=p.parse_args()
D=Path('data');O=Path('outputs');O.mkdir(exist_ok=True)
names=['person','bicycle','car','motorcycle','bus','truck']
vd={1:0,2:0,3:1,4:2,10:3,9:4,6:5}
co={0:0,1:1,2:2,3:3,5:4,7:5}
ck=O/'train/weights/best.pt'
if a.stage=='prepare':
    setm={}
    for split, archive, count in [('train','train',a.train_size),('val','val',a.val_size),('test','test-dev',a.test_size)]:
        out_y=D/'labels'/split;out_x=D/'images'/split
        for x in (out_y,out_x):x.mkdir(exist_ok=True,parents=True)
        with zipfile.ZipFile(Path('raw')/(archive+'.zip')) as z:
            js={Path(q).stem:q for q in z.namelist() if '/images/' in q and q.lower().endswith(('.jpg','.jpeg','.png'))}
            ann={Path(q).stem:q for q in z.namelist() if '/annotations/' in q and q.endswith('.txt')}
            picks=sorted(random.Random(a.seed).sample(sorted(js.keys() & ann.keys()),count));rows=[];counts=collections.Counter()
            for j,stem in enumerate(picks,1):
                blob=z.read(js[stem]); local=out_x/(stem+Path(js[stem]).suffix.lower());local.write_bytes(blob)
                with Image.open(local) as im:w,h=im.size
                labels=[];bb=[];scores=collections.Counter()
                for line in z.read(ann[stem]).decode('utf-8-sig').splitlines():
                    if not line.strip():continue
                    x,y,bw,bh,valid,c,*_=map(int,line.strip().rstrip(',').split(','))
                    if valid<=0 or c not in vd:continue
                    x1,y1=max(x,0),max(y,0);x2,y2=min(x+bw,w),min(y+bh,h)
                    if x2<=x1 or y2<=y1:continue
                    bw,bh=x2-x1,y2-y1;c=vd[c];scores[c]+=1
                    labels.append(f'{c} {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {bw/w:.8f} {bh/h:.8f}')
                    bb.append([c+1,x1,y1,bw,bh])
                (out_y/(stem+'.txt')).write_text('\n'.join(labels)+ ('\n' if labels else ''))
                counts.update(scores)
                rows.append({'id':j,'file':local.name,'w':w,'h':h,'boxes':bb,'sha256':hashlib.sha256(blob).hexdigest()})
        setm[split]={'source':archive,'size':len(rows),'class_counts':dict(counts),'small':sum(b[3]*b[4]<1024 for r in rows for b in r['boxes']),'images':rows}
    ss=[{r['sha256'] for r in setm[x]['images']} for x in ['train','val','test']]
    assert not(ss[0]&ss[1] or ss[0]&ss[2] or ss[1]&ss[2]),'Shared image across splits'
    (D/'manifest.json').write_text(json.dumps(setm,indent=2))
    (D/'visdrone_subset.yaml').write_text(yaml.safe_dump({'path':str(D.resolve()),'train':'images/train','val':'images/val','test':'images/test','names':names}))
    print(json.dumps({s:{k:v for k,v in d.items() if k!='images'} for s,d in setm.items()},indent=2))
    raise SystemExit
from ultralytics import YOLO
import torch
torch.set_num_threads(6)
if a.stage=='train':
    YOLO('yolov8n.pt').train(data=str((D/'visdrone_subset.yaml').resolve()),imgsz=a.imgsz,batch=a.batch,epochs=a.epochs,device=a.device,optimizer='AdamW',lr0=.002,lrf=.1,seed=a.seed,deterministic=True,workers=0,patience=0,project=str(O.resolve()),name='train',exist_ok=True,plots=True,pretrained=True,verbose=True)
    assert ck.is_file(),ck
    raise SystemExit

import cv2
def iou(x,y):
    ax,ay,aw,ah=x;bx,by,bw,bh=y
    overlap=max(0,min(ax+aw,bx+bw)-max(ax,bx))*max(0,min(ay+ah,by+bh)-max(ay,by))
    return overlap/max(aw*ah+bw*bh-overlap,1e-9)
def boxlist(r,mapping,sid):
    ds=[]
    if r.boxes is None:return ds
    for xyz,c,s in zip(r.boxes.xyxy.cpu().tolist(),r.boxes.cls.cpu().tolist(),r.boxes.conf.cpu().tolist()):
        if int(c) not in mapping:continue
        x,y,x2,y2=xyz
        ds.append({'image_id':sid,'category_id':mapping[int(c)]+1,'bbox':[x,y,x2-x,y2-y],'score':s})
    return ds
def draw(img, box, color, label=None):
    x,y,w,h=map(round,box); cv2.rectangle(img,(x,y),(x+w,y+h),color,1,cv2.LINE_AA)
    if label:
        cv2.putText(img,label,(x,max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.36,color,1,cv2.LINE_AA)
if a.stage=='demo':
    if not a.source:raise SystemExit('Please supply an authorized live camera or real-time video stream with --source.')
    cap=cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
    if not cap.isOpened():raise SystemExit('Unable to open video stream')
    model=YOLO(str(ck)); fps=12;size=(960,540)
    video=cv2.VideoWriter(str(O/'realtime-demo.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,size)
    assert video.isOpened()
    start=time.monotonic();frames=0;last=None;detect=0
    while time.monotonic()-start<a.seconds:
        ok,fr=cap.read()
        if not ok:break
        fr=cv2.resize(fr,size); t=time.perf_counter()
        r=model.predict(fr,imgsz=a.imgsz,device=a.device,conf=.22,verbose=False)[0]
        ds=boxlist(r,{i:i for i in range(6)},0);detect+=len(ds)
        elapsed=time.perf_counter()-t
        for d in ds:draw(fr,d['bbox'],(25,240,150),f"{names[d['category_id']-1]} {d['score']:.2f}")
        cv2.rectangle(fr,(0,0),(960,34),(28,26,22),-1)
        cv2.putText(fr,f'Fine-tuned YOLOv8n  |  {1/max(elapsed,0.001):.1f} processing FPS',(12,23),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        last=fr
        while frames<min(round(a.seconds*fps),round((time.monotonic()-start)*fps)):
            video.write(fr);frames+=1
    cap.release();video.release()
    if frames/fps<15 or detect==0:raise SystemExit(f'Demo does not meet evidence requirement: {frames/fps:.1f}s, {detect} detections')
    print(json.dumps({'seconds':frames/fps,'predictions_above_threshold':detect,'source_type':'camera' if a.source.isdigit() else 'video stream/file input'}))
    raise SystemExit
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows=json.loads((D/'manifest.json').read_text())['test']['images']
g=COCO()
g.dataset={'info':{},'images':[{'id':r['id'],'width':r['w'],'height':r['h'],'file_name':r['file']} for r in rows],
 'categories':[{'id':i+1,'name':n} for i,n in enumerate(names)],'annotations':[]}
for r in rows:
    for c,x,y,w,h in r['boxes']:
        g.dataset['annotations'].append({'id':len(g.dataset['annotations'])+1,'image_id':r['id'],'category_id':c,'bbox':[x,y,w,h],'area':w*h,'iscrowd':0})
g.createIndex()
summary={}
preds={}
crowd_ids={r['id'] for r in sorted(rows,key=lambda r:len(r['boxes']),reverse=True)[:max(5,len(rows)//4)]}
for label,weights,mapping in [('baseline','yolov8n.pt',co),('fine_tuned',str(ck),{i:i for i in range(6)})]:
    model=YOLO(weights);times=[];pred=[]
    model.predict(str(D/'images/test'/rows[0]['file']),imgsz=a.imgsz,device=a.device,conf=.001,verbose=False,max_det=300)
    for r in rows:
        im=cv2.imread(str(D/'images/test'/r['file']))
        t=time.perf_counter()
        out=model.predict(im,imgsz=a.imgsz,device=a.device,verbose=False,conf=.001,iou=.70,max_det=300,rect=False)[0]
        times.append((time.perf_counter()-t)*1000)
        pred.extend(boxlist(out,mapping,r['id']))
    assert pred,'No predictions to evaluate'
    preds[label]=pred
    def score(scope=None):
        ev=COCOeval(g,g.loadRes(pred),'bbox')
        ev.params.maxDets=[1,10,100]
        if scope is not None:ev.params.imgIds=sorted(scope)
        ev.evaluate();ev.accumulate();ev.summarize();return ev.stats
    s=score()
    precision_data=[]
    recall_data=[]
    for scope in [set(r['id'] for r in rows),crowd_ids]:
        gts=[(r['id'],b) for r in rows if r['id'] in scope for b in r['boxes']]
        by=collections.defaultdict(list)
        for idx,(rid,b) in enumerate(gts):by[(rid,b[0])].append((idx,b[1:]))
        used=set();tp=fp=0;sent=[]
        for x in sorted((q for q in pred if q['score']>=.25 and q['image_id'] in scope),key=lambda q:q['score'],reverse=True):
            best=max(((iou(x['bbox'],b),j) for j,b in by[x['image_id'],x['category_id']] if j not in used),default=(0,-1))
            hit=best[0]>=.5
            if hit:used.add(best[1]);tp+=1
            else:fp+=1
            sent.append((x['score'],hit))
        precision_data.append((tp,fp,len(gts)-tp,sent))
    tp,fp,fn,sent=precision_data[0];ct,cf,cn,_=precision_data[1]
    def avg(q):return float(np.mean(q)) if q else None
    vals=score(crowd_ids)
    summary[label]={'precision':tp/max(tp+fp,1),'recall':tp/max(tp+fn,1),'mAP50':float(s[1]),'mAP50_95':float(s[0]),'AP_small':float(s[3]),'ms':float(np.mean(times)),'fps':float(1000/np.mean(times)),'tp':tp,'fp':fp,'fn':fn,'mean_tp_conf':avg([x for x,h in sent if h]),'mean_fp_conf':avg([x for x,h in sent if not h]),'crowd_AP50':float(vals[1]),'crowd_precision':ct/max(ct+cf,1),'crowd_recall':ct/max(ct+cn,1)}
    (O/(label+'-predictions.json')).write_text(json.dumps(pred))
(O/'metrics.json').write_text(json.dumps(summary,indent=2))
metric_keys=['precision','recall','mAP50','mAP50_95','AP_small']
x=np.arange(len(metric_keys));fig,ax=plt.subplots(figsize=(8,3.8))
for i,(key,d) in enumerate(summary.items()):ax.bar(x+(.35*i-.175),[d[m] for m in metric_keys],.35,label=key.replace('_',' '))
ax.set_xticks(x,metric_keys);ax.set_ylim(0,1);ax.legend();ax.set_ylabel('Score');ax.grid(axis='y',alpha=.15);fig.tight_layout();fig.savefig(O/'comparison.png',dpi=170);plt.close(fig)
samples=sorted(random.Random(a.seed+1).sample(rows,5),key=lambda r:r['id'])
(O/'sample-ids.json').write_text(json.dumps([r['file'] for r in samples]))
for i,r in enumerate(samples,1):
    image=cv2.imread(str(D/'images/test'/r['file']));panels=[]
    for title,key in [('Ground truth',None),('Baseline','baseline'),('Fine-tuned','fine_tuned')]:
        pane=image.copy()
        if key:
            for q in preds[key]:
                if q['image_id']==r['id'] and q['score']>=.25:draw(pane,q['bbox'],(25,230,145),f"{names[q['category_id']-1]} {q['score']:.2f}")
        else:
            for c,*b in r['boxes']:draw(pane,b,(25,220,255))
        pane=cv2.resize(pane,(640,360));cv2.rectangle(pane,(0,0),(640,32),(28,25,22),-1);cv2.putText(pane,title,(10,22),cv2.FONT_HERSHEY_SIMPLEX,.63,(255,255,255),1,cv2.LINE_AA);panels.append(pane)
    cv2.imwrite(str(O/f'sample-{i}.jpg'),np.concatenate(panels,axis=1))
print(json.dumps(summary,indent=2))
