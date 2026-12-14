from pathlib import Path
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
import json,csv,os
work=Path('outputs');m=json.loads((work/'metrics.json').read_text())
ds=json.loads(Path('data/manifest.json').read_text());sample_names=json.loads((work/'sample-ids.json').read_text())
vals=list(csv.DictReader((work/'train/results.csv').open()))
base,ft=m['baseline'],m['fine_tuned'];D='#142949';T='#257D79';L='#EDF5FA'
S={k:ParagraphStyle(k,fontName='Helvetica-Bold' if k in ['label','h','main','head'] else 'Helvetica',fontSize=s,leading=t,textColor=colors.HexColor(c),spaceAfter=b) for k,s,t,c,b in [('label',9,12,T,8),('main',29,33,D,14),('h',13,17,D,5),('p',10,14,D,7),('small',8.5,11,D,5),('head',9,12,'#FFFFFF',0),('cell',9,12,D,0)]}
f=[]
def p(t,k='p'):f.append(Paragraph(t,S[k]))
def h(t):p(t,'h')
def page(n,t):p(n,'label');p(t,'main')
def pic(path,w,max_h):
    with open(path,'rb') as x:
        iw,ih=ImageReader(x).getSize()
    s=min(w/iw,max_h/ih)
    f.append(Image(str(path),width=iw*s,height=ih*s,hAlign='LEFT'));f.append(Spacer(1,6))
def tbl(r,width):
    t=Table([[Paragraph(str(x),S['head' if i==0 else 'cell']) for x in row] for i,row in enumerate(r)],colWidths=width,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor(D)),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor(L),colors.white]),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    f.append(t);f.append(Spacer(1,10))
def link(title,url):return f'<link href="{url}" color="{T}">{title}</link>'
def percent(x):return 'n/a' if x is None or x<0 else f'{100*x:.1f}%'
def pp(v):return f'{100*v:+.1f} percentage points'
def move(v):return 'rose' if v>0 else 'fell' if v<0 else 'did not change'
page('AI 375 COMPUTER VISION / ASSIGNMENT 2','Small Object Detection<br/>with YOLOv8')
p('<b>Experiment:</b> VisDrone2019-DET &nbsp; | &nbsp; <b>Architecture:</b> YOLOv8n')
p(f'Fine-tuning changed mAP@0.5 from {percent(base["mAP50"])} to {percent(ft["mAP50"])} and small-object AP from {percent(base["AP_small"])} to {percent(ft["AP_small"])} on the same 120 held-out VisDrone test-dev images. These scores describe the six-class subset, not the full benchmark.')
h('Research objective')
p('Test whether adaptation to aerial imagery improves detection of small and crowded objects. The control is the original COCO-pretrained YOLOv8n checkpoint. The treatment initializes from the same checkpoint and is fine-tuned on VisDrone training images. The validation split monitors learning and selects best.pt; the test split is reserved for comparison.')
h('Dataset and split')
tbl([['Split','Original split','Selected images','Kept boxes','Small boxes'],
*[ [q,ds[q]['source'],ds[q]['size'],sum(ds[q]['class_counts'].values()),ds[q]['small']] for q in ['train','val','test']]],[89,112,100,100,110])
p('We independently sampled images from the original three splits using seed 375. No image byte hash appeared in two selected splits. The class vocabulary shared by VisDrone and COCO is person, bicycle, car, motorcycle, bus, and truck. VisDrone pedestrian and people were combined as person; motor was treated as motorcycle. Non-common, invalid and ignored annotations were excluded. Boxes were clipped at image boundaries and converted to normalized YOLO coordinates.')
h('Training configuration')
tbl([['Setting','Actual value'],['Model and resolution','YOLOv8n; 512 pixels for both models'],['Epochs and batch size',f'{len(vals)} completed epochs; batch 8'],['Optimization','AdamW, initial learning rate 0.002, final LR multiplier 0.1; seed 375'],['Runtime','Separate cloud VM CPU; Python 3.12; PyTorch 2.7.1 CPU; Ultralytics 8.3.200']],[173,338])
p('YOLOv8n shape is retained; the detector head uses six target classes after fine-tuning. Pretrained overlapping tensors initialize the run. Training and validation were not run on the student computer.','small')
f.append(PageBreak())
page('RESULTS / HELD-OUT TEST-DEV','Baseline versus fine-tuned')
fmt={'ms':lambda x:f'{x:.2f} ms','fps':lambda x:f'{x:.2f}','fp':str,'tp':str,'fn':str}
measure=[('Precision','precision'),('Recall','recall'),('mAP@0.5','mAP50'),('mAP@0.5:0.95','mAP50_95'),('Small-object AP','AP_small'),('Mean inference time','ms'),('Estimated FPS','fps'),('False positives at confidence 0.25','fp'),('Mean confidence, true positives','mean_tp_conf'),('Mean confidence, false positives','mean_fp_conf'),('Crowded-quartile AP@0.5','crowd_AP50')]
tbl([['Metric','Baseline','Fine-tuned']]+[[n,fmt.get(k,percent)(base[k]),fmt.get(k,percent)(ft[k])] for n,k in measure],[255,128,128])
pic(work/'comparison.png',500,220)
p('Precision, recall and false positives use confidence 0.25 and class-aware one-to-one matching at IoU 0.5. COCO AP uses scores across thresholds and up to 100 detections per image. Small means original box area under 32×32 pixels. The crowded quartile is the 30 test images with the most supported annotations. Mean latency includes preprocessing, inference and NMS, but excludes image reads; FPS is the reciprocal of mean latency.','small')
f.append(PageBreak())
page('RESULTS / TRAINING AND INTERPRETATION','What changed after fine-tuning')
pic(work/'train/results.png',510,300)
h('Observed behavior')
p(f'On the held-out test subset, mAP@0.5 {move(ft["mAP50"]-base["mAP50"])} by {pp(ft["mAP50"]-base["mAP50"])}; mAP@0.5:0.95 changed by {pp(ft["mAP50_95"]-base["mAP50_95"])}. Small-object AP changed by {pp(ft["AP_small"]-base["AP_small"])}. Crowded-scene AP@0.5 moved from {percent(base["crowd_AP50"])} to {percent(ft["crowd_AP50"])}.')
p(f'At the fixed confidence cutoff, the baseline logged {base["tp"]} true positives and {base["fp"]} false positives; the fine-tuned model logged {ft["tp"]} true positives and {ft["fp"]} false positives. Confidence should not be compared directly as calibration: both heads were trained on different label distributions.')
h('Limits and conclusions')
p('This is one training run and one held-out subset. Position, overlap and resolution affect recognition of tiny objects; resize can erase valuable pixels. Excluded VisDrone categories and ignored regions are not scored using the official ignore-region matching protocol, so detections near them can count as false positives. Results should not be compared directly with official leaderboard numbers.')
p('A stronger follow-up would repeat the experiment across seeds, use the full split, and compare larger input resolutions or tiling under a measured latency budget. The comparison reported here isolates this particular training recipe and shared class subset.')
f.append(PageBreak())
page('VISUAL EVIDENCE / IDENTICAL TEST IMAGES','Five matched examples')
for i,n in enumerate(sample_names[:3],1):
    h(f'{i} | {n}');pic(work/f'sample-{i}.jpg',510,104)
p('Left: ground truth. Middle: original baseline. Right: fine-tuned model. Predictions are shown at confidence ≥ 0.25. Use the full-resolution images in the source package to inspect individual confidence labels.','small')
f.append(PageBreak())
page('VISUAL EVIDENCE / REPRODUCIBILITY','Remaining examples and files')
for i,n in enumerate(sample_names[3:],4):
    h(f'{i} | {n}');pic(work/f'sample-{i}.jpg',510,104)
h('Demo and reproducibility')
demo=work/'YOLOv8n-Live-Stream-Demo.mp4'
p('The demo records model output on a real video replayed as a paced loopback stream, not a live webcam. Boxes, labels, confidences and measured processing FPS are drawn by the inference loop.' if demo.exists() else 'Real-time detection video is not available in this version. The source contains a streaming demo entry point; no video result is claimed.')
repo=os.environ.get('CV_GITHUB_URL')
p('Source repository: '+link(repo,repo) if repo else 'GitHub link: pending. The full executable source, README, training configuration and best.pt are packaged separately. Add the verified repository URL to this line before final hand-in.')
h('References')
p(link('VisDrone official dataset repository','https://github.com/VisDrone/VisDrone-Dataset')+'<br/>'+link('Ultralytics VisDrone dataset documentation','https://docs.ultralytics.com/datasets/detect/visdrone/')+'<br/>'+link('Ultralytics validation documentation','https://docs.ultralytics.com/modes/val/')+'<br/>'+link('OpenCV sample video (demo input when used)','https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi'),'small')
def footer(c,d):
    c.setFont('Helvetica',8);c.setStrokeColor(colors.HexColor('#C4D4E0'));c.line(42,41,553,41);c.setFillColor(colors.HexColor(D));c.drawString(42,27,'AI 375 / COMPUTER VISION / YOLOv8n');c.drawRightString(553,27,f'{d.page:02d}')
SimpleDocTemplate(str(work/'AI375-YOLOv8-Technical-Report.pdf'),pagesize=(595.28,841.89),leftMargin=42,rightMargin=42,topMargin=45,bottomMargin=50,title='AI 375 | YOLOv8 Baseline and Fine-Tuning').build(f,onFirstPage=footer,onLaterPages=footer)
