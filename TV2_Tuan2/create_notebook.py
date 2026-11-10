import json
from pathlib import Path
root=Path('.')
def md(s): return {'cell_type':'markdown','metadata':{},'source':s.strip().splitlines(keepends=True)}
def code(s): return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.strip().splitlines(keepends=True)}
cells=[]
cells.append(md('''# TV2 tuần 2 — Huấn luyện 6 cấu hình 3D ResUNet
Chọn GPU A100 nếu có, chạy các cell theo thứ tự. Notebook chứa bản mã mô hình và huấn luyện chụp từ main sau khi merge; không cần clone GitHub. Tập test không dùng để chọn mô hình. Mặc định dùng 1.479 ca (loại ISPY2_601489) và bộ NPZ TV1 hiện hữu. C3 của bộ này có thể khác CEHS của TV3, cần thống nhất bộ dữ liệu trước khi so sánh M2. Các file ảnh chứa VOI được định vị bằng expert mask, nên kết quả phụ thuộc thông tin này.'''))
cells.append(code('''from google.colab import drive
from pathlib import Path
import sys, subprocess, os, json, hashlib, types, random, time, gc, csv

drive.mount('/content/drive')
PROJECT = Path('/content/drive/MyDrive/CS406-SCB-TumorSeg')
DATA = PROJECT / 'data_real'
METADATA = DATA / 'tv2_step3_1479/splits_metadata_1479.csv'
NPZ_DIR = DATA / 'processed/npz_96x96x96'
OUTPUT = DATA / 'tv2_week2_resunet_1479'
print('Dữ liệu:', NPZ_DIR, '\\nMetadata:', METADATA, '\\nKết quả:', OUTPUT)
'''))
cells.append(md('''## Cài đặt và kiểm tra GPU
Notebook yêu cầu GPU để tránh vô tình huấn luyện 6 runs bằng CPU. Trên GPU không hỗ trợ bf16, engine sẽ dùng fp32.'''))
cells.append(code('''subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'monai>=1.3,<1.6', 'pandas>=2,<3', 'matplotlib>=3,<4'], check=True)
import torch, monai, numpy as np, pandas as pd
import matplotlib.pyplot as plt
if not torch.cuda.is_available():
    raise RuntimeError('Chọn Runtime > Change runtime type > GPU, sau đó chạy lại notebook.')
print('GPU:', torch.cuda.get_device_name(0), '| bf16:', torch.cuda.is_bf16_supported())
print('Torch:', torch.__version__, '| MONAI:', monai.__version__)
'''))
files=['src/datasets/mama_mia.py','src/engine/trainer.py','src/losses/dice_bce.py','src/models/film.py','src/models/resunet3d.py']
cells.append(md('''## Mã mô hình, dữ liệu và engine
Các cell sau chứa mã nguồn của dự án đã merge. Chạy tất cả các cell mã trước phần cấu hình.'''))
cells.append(code('''# Tạo các package tạm trong RAM; không ghi đè source trong Drive.
for name in ('src', 'src.datasets', 'src.engine', 'src.losses', 'src.models'):
    module = types.ModuleType(name)
    module.__path__ = []
    sys.modules[name] = module
SOURCE_TEXT = {}
def register_module(name, source):
    module = types.ModuleType(name)
    module.__file__ = '<notebook:' + name + '>'
    sys.modules[name] = module
    SOURCE_TEXT[name] = source
    exec(compile(source, module.__file__, 'exec'), module.__dict__)
'''))
for f in files:
 name=f[:-3].replace('/','.')
 content=(root/f).read_text(encoding='utf-8')
 cells.append(code('register_module('+repr(name)+', '+repr(content)+')\n'))
cells.append(code('''from src.datasets.mama_mia import build_loaders
from src.engine.trainer import Trainer, LinearWarmupCosineAnnealingLR
from src.losses.dice_bce import DiceBCELoss
from src.models.resunet3d import SCBResUNet3D
from monai.utils import set_determinism

# Có thể chỉnh các giá trị trước khi chạy. Đổi EXPERIMENT nếu thay bộ dữ liệu/cấu hình.
EXPERIMENT = 'M1_1479_v1'
IP3_SOURCE_NOTE = 'TV1 NPZ: C3 PE+CLAHE; xac minh voi nhom truoc khi so sanh CEHS'
EPOCHS, WARMUP, BATCH_SIZE = 120, 5, 2
LR, WEIGHT_DECAY = 3e-4, 1e-5
PATCH_SIZE = (96, 96, 96)
NUM_WORKERS, CACHE_RATE = 2, 0.0
SW_BATCH_SIZE, SW_OVERLAP = 2, 0.5
SAVE_LAST_EVERY, SEED = 1, 42
RUNS = [('run01','IP1_post1',False), ('run02','IP1_post1',True),
        ('run03','IP2_sub',False), ('run04','IP2_sub',True),
        ('run05','IP3_multi',False), ('run06','IP3_multi',True)]
SELECTED_RUNS = [x[0] for x in RUNS]  # Có thể chọn một số run nếu cần.
'''))
cells.append(md('''## Kiểm tra dữ liệu và khóa cấu hình
Không tự đổi sang bộ dữ liệu khác nếu thiếu file. Cấu hình và hash metadata được ghi vào Drive; đổi dữ liệu, mã hoặc thông số thì đặt tên EXPERIMENT mới để tránh trộn checkpoint.'''))
cells.append(code('''if not METADATA.is_file() or not NPZ_DIR.is_dir():
    raise FileNotFoundError(f'Kiểm tra đường dẫn metadata/NPZ: {METADATA} | {NPZ_DIR}')
frame = pd.read_csv(METADATA)
required = {'patient_id','dataset','tumor_subtype','subtype_id','split','sample_weight'}
if not required.issubset(frame.columns):
    raise ValueError(f'Thiếu cột metadata: {required - set(frame.columns)}')
if len(frame) != 1479 or frame.patient_id.duplicated().any() or 'ISPY2_601489' in set(frame.patient_id):
    raise ValueError('Metadata phải có 1.479 ca duy nhất và không chứa ISPY2_601489.')
if not frame['split'].isin(['train','val','test']).all() or (frame.groupby('split').size().reindex(['train','val','test'],fill_value=0)==0).any():
    raise ValueError('Kiểm tra các tập train/val/test trong metadata.')
missing = [str(x) for x in frame.patient_id if not (NPZ_DIR / f'{x}.npz').is_file()]
if missing: raise FileNotFoundError(f'Thiếu {len(missing)} file NPZ. Ví dụ: {missing[:10]}')
if not SELECTED_RUNS or not set(SELECTED_RUNS).issubset({r[0] for r in RUNS}):
    raise ValueError('SELECTED_RUNS không hợp lệ')
metadata_hash = hashlib.sha256(METADATA.read_bytes()).hexdigest()
source_hash = hashlib.sha256(''.join(SOURCE_TEXT[k] for k in sorted(SOURCE_TEXT)).encode()).hexdigest()
settings = dict(metadata_sha256=metadata_hash, source_sha256=source_hash, npz_dir=str(NPZ_DIR),
                ip3_source_note=IP3_SOURCE_NOTE, epochs=EPOCHS, warmup=WARMUP, batch_size=BATCH_SIZE,
                lr=LR, weight_decay=WEIGHT_DECAY, patch_size=list(PATCH_SIZE), seed=SEED,
                torch_version=str(torch.__version__), monai_version=str(monai.__version__),
                channels=[32,64,128,256,320], sampler='balanced_power_0.5', cache_rate=CACHE_RATE,
                sw_batch_size=SW_BATCH_SIZE, sw_overlap=SW_OVERLAP, amp_bf16=bool(torch.cuda.is_bf16_supported()))
EXP_DIR = OUTPUT / EXPERIMENT
EXP_DIR.mkdir(parents=True, exist_ok=True)
manifest = EXP_DIR / 'experiment.json'
if manifest.exists():
    if json.loads(manifest.read_text(encoding='utf-8')) != settings:
        raise ValueError('Cấu hình khác checkpoint trước. Đổi EXPERIMENT hoặc khôi phục cấu hình cũ.')
else:
    if any(EXP_DIR.iterdir()): raise RuntimeError('Thư mục có nội dung nhưng chưa có experiment.json; chọn EXPERIMENT khác.')
    manifest.write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding='utf-8')
print('Ca:',len(frame),'| Phân bố:',frame.groupby('split').size().to_dict())
print('Các run:',SELECTED_RUNS,'| Nơi lưu:', EXP_DIR)
'''))
cells.append(md('''## Smoke test 6 cấu hình
Thử forward/backward với tensor giả và mạng nhỏ để kiểm tra số kênh, FiLM và deep supervision. Đây không phải kết quả huấn luyện.'''))
cells.append(code('''torch.manual_seed(SEED)
for run_id, mode, use_film in RUNS:
    channels = 3 if mode == 'IP3_multi' else 1
    m = SCBResUNet3D(in_channels=channels, channels=(4,8,16,24,32), use_film=use_film, deep_supervision=True).cuda().train()
    x = torch.randn(1, channels, 32, 32, 32, device='cuda')
    y = (torch.rand(1, 1, 32, 32, 32, device='cuda') > .9).float()
    preds = m(x, subtype=torch.tensor([1], device='cuda'))
    loss = DiceBCELoss()(preds, y)
    if not torch.isfinite(loss): raise ValueError(f'{run_id}: loss không hợp lệ')
    loss.backward()
    print(run_id, mode, 'FiLM:', use_film, '| smoke test OK')
    del m, x, y, preds, loss
    torch.cuda.empty_cache()
'''))
cells.append(md('''## Huấn luyện 6 run tuần tự
Mỗi epoch lưu `last.pt`; `best.pt` dựa trên validation Dice. Nếu Colab ngắt, chạy lại notebook với cùng EXPERIMENT và cấu hình để tiếp tục. Mất trạng thái lấy mẫu ngẫu nhiên khi nối phiên nên tiến trình tiếp tục không hoàn toàn giống một phiên chạy liên tục.'''))
cells.append(code('''def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed); set_determinism(seed=seed)

def summarize():
    records=[]
    for run_id, ip_mode, film in RUNS:
        directory=EXP_DIR / run_id
        hist=directory / 'history.csv'
        summary=directory / 'run_summary.json'
        ckpt=directory / 'best.pt'
        item={'run_id':run_id, 'ip_mode':ip_mode, 'use_film':film,
              'completed':False, 'best_checkpoint':str(ckpt) if ckpt.is_file() else ''}
        if summary.is_file(): item.update(json.loads(summary.read_text(encoding='utf-8')))
        if hist.is_file():
            h=pd.read_csv(hist)
            if not h.empty: item.update(epochs_logged=int(h.epoch.max()), best_val_dice_from_history=float(h.val_dice.max()))
        records.append(item)
    result=pd.DataFrame(records)
    result.to_csv(EXP_DIR / 'summary.csv',index=False)
    return result

for run_id, mode, use_film in RUNS:
    if run_id not in SELECTED_RUNS: continue
    run_dir=EXP_DIR / run_id
    completed=run_dir / 'run_summary.json'
    if completed.is_file() and json.loads(completed.read_text()).get('completed'):
        if not (run_dir / 'best.pt').is_file(): raise RuntimeError(f'{run_id}: thiếu best.pt')
        print(run_id, 'đã hoàn thành, bỏ qua.')
        continue
    print(f'\\n===== {run_id} | {mode} | FiLM={use_film} =====',flush=True)
    seed_all(SEED)
    loaders = build_loaders(METADATA, NPZ_DIR, ip_mode=mode, batch_size=BATCH_SIZE,
        patch_size=PATCH_SIZE, num_workers=NUM_WORKERS, cache_rate=CACHE_RATE, seed=SEED,
        use_weighted_sampler=True, sampler_power=0.5)
    model=SCBResUNet3D(in_channels=3 if mode=='IP3_multi' else 1,
        channels=(32,64,128,256,320), use_film=use_film, deep_supervision=True).cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY)
    scheduler=LinearWarmupCosineAnnealingLR(optimizer,warmup_epochs=min(WARMUP,EPOCHS-1),max_epochs=EPOCHS,min_lr=1e-6)
    trainer=Trainer(model,optimizer,DiceBCELoss(weights=(1.,.5,.25)),scheduler=scheduler,
        device='cuda',use_amp=True,val_roi_size=PATCH_SIZE,sw_batch_size=SW_BATCH_SIZE,sw_overlap=SW_OVERLAP)
    run_config={**settings,'run_id':run_id,'arch':'M1','ip_mode':mode,'use_film':use_film}
    try:
        trainer.fit(loaders['train'],loaders['val'],epochs=EPOCHS,output_dir=run_dir,
            run_config=run_config,resume=True,save_last_every=SAVE_LAST_EVERY,early_stopping_patience=None)
    finally:
        summarize()
        del trainer, optimizer, scheduler, model, loaders
        gc.collect(); torch.cuda.empty_cache()

print(summarize().to_string(index=False))
'''))
cells.append(md('''## Báo cáo và kiểm tra hoàn thành
Sáu checkpoint chỉ được xem là hoàn tất khi mỗi run có `completed=True` và `best.pt` tồn tại. Biểu đồ và CSV lưu trong thư mục thí nghiệm trên Drive.'''))
cells.append(code('''summary = summarize()
display(summary[['run_id','ip_mode','use_film','completed','best_checkpoint']])
fig, axes = plt.subplots(1, 2, figsize=(14,5))
for run_id, mode, use_film in RUNS:
    hist = EXP_DIR / run_id / 'history.csv'
    if hist.is_file():
        h = pd.read_csv(hist)
        axes[0].plot(h.epoch,h.train_loss,label=run_id)
        axes[1].plot(h.epoch,h.val_dice,label=run_id)
for ax,title in zip(axes,['Training loss','Validation Dice']):
    ax.set_title(title); ax.set_xlabel('Epoch'); ax.legend(); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(EXP_DIR / 'learning_curves.png',dpi=160); plt.show()
complete = sum(bool(r.completed) and bool(r.best_checkpoint) for r in summary.itertuples())
print(f'Hoàn tất: {complete}/6 | Kết quả: {EXP_DIR}')
'''))
out=Path('TV2_Tuan2/TV2_Tuan2_ResUNet_6Runs.ipynb')
for index, cell in enumerate(cells):
    cell['id'] = f'tv2-week2-{index:02d}'
out.write_text(json.dumps({'cells':cells,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'colab':{'name':out.name}},'nbformat':4,'nbformat_minor':5},indent=1,ensure_ascii=False),encoding='utf-8')
print('Generated',out,len(cells),'cells')
