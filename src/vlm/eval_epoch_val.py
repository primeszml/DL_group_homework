import argparse, json, os, shutil
from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm
from src.utils.metrics import compute_binary_metrics, save_json
from src.utils.paths import checkpoint_dir, images_dir, load_config, predictions_dir, raw_data_dir, results_metrics_dir

def load_cache(paths):
    by_id = {}
    for p in paths:
        if not p.exists(): continue
        cur = {}
        for ln in p.read_text(encoding='utf-8').splitlines():
            if not ln.strip(): continue
            try:
                r = json.loads(ln)
                sid = str(r.get('sample_id', ''))
                if sid: cur[sid] = r
            except Exception: pass
        if len(cur) > len(by_id): by_id = cur
    return by_id

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epoch', type=int, required=True)
    ap.add_argument('--lora-path', type=str, required=True)
    ap.add_argument('--batch-size', type=int, default=8)
    ap.add_argument('--no-4bit', action='store_true')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--copy-best', action='store_true')
    args = ap.parse_args()
    cfg = load_config(); vcfg = cfg['vlm']
    df = pd.read_csv(raw_data_dir() / 'val.csv')
    if 'sample_id' not in df.columns: df['sample_id'] = [f'val_{i:05d}' for i in range(len(df))]
    pr = predictions_dir(); sd = Path(os.environ.get('DL_STORAGE_DIR', str(pr.parent)))
    cands = [pr / f'pred_vlm_lora_epoch{args.epoch}_val.jsonl', pr / f'pred_vlm_lora_ep{args.epoch}_val.jsonl', sd / 'predictions' / f'pred_vlm_lora_epoch{args.epoch}_val.jsonl', sd / 'predictions' / f'pred_vlm_lora_ep{args.epoch}_val.jsonl', sd / 'results' / 'predictions' / f'pred_vlm_lora_epoch{args.epoch}_val.jsonl', sd / 'results' / 'predictions' / f'pred_vlm_lora_ep{args.epoch}_val.jsonl']
    cached = {} if args.overwrite else load_cache(cands)
    oj = pr / f'pred_vlm_lora_epoch{args.epoch}_val.jsonl'; oc = pr / f'pred_vlm_lora_epoch{args.epoch}_val.csv'
    missing = [i for i, r in df.iterrows() if str(r['sample_id']) not in cached]
    print(f'[Val Epoch {args.epoch}] Cached={len(cached)}/{len(df)} | Missing={len(missing)}', flush=True)
    if missing:
        from src.vlm.infer_vlm import infer_image_batch, load_vlm_model
        if not args.overwrite and cached and not oj.exists(): oj.write_text('\n'.join(json.dumps(v, ensure_ascii=False) for v in cached.values()) + '\n', encoding='utf-8')
        model, proc = load_vlm_model(base_model=vcfg['base_model'], lora_path=args.lora_path, load_in_4bit=not args.no_4bit)
        ir = images_dir('val')
        with oj.open('w' if args.overwrite or not cached else 'a', encoding='utf-8') as f:
            for st in tqdm(range(0, len(missing), args.batch_size), desc=f'Val Epoch {args.epoch}', mininterval=60.0):
                rows = [df.iloc[i] for i in missing[st:st+args.batch_size]]
                imgs = [Image.open(ir / f"{r['sample_id']}.png").convert('RGB') for r in rows]
                preds = infer_image_batch(model, proc, imgs, max_new_tokens=int(vcfg.get('max_new_tokens', 110)))
                for r, (lbl, ev, ok, raw) in zip(rows, preds):
                    rec = {'sample_id': str(r['sample_id']), 'y_true': str(r['label']), 'scam_type': str(r.get('scam_type', '')), 'y_pred': str(lbl), 'evidence': ev, 'valid_json': bool(ok), 'raw_output': raw}
                    cached[rec['sample_id']] = rec; f.write(json.dumps(rec, ensure_ascii=False) + '\n')
                f.flush()
    ordered = [cached[str(r['sample_id'])] for _, r in df.iterrows()]
    pd.DataFrame(ordered).to_csv(oc, index=False)
    yt = [str(r['label']) for _, r in df.iterrows()]; yp = [str(cached[str(r['sample_id'])]['y_pred']) for _, r in df.iterrows()]
    vc = sum(1 for r in ordered if bool(r.get('valid_json', False)))
    m = compute_binary_metrics(yt, yp); m['valid_json_rate'] = round(vc / max(1, len(ordered)), 4); m['epoch'] = int(args.epoch)
    lp = results_metrics_dir() / 'vlm_lora_train_log.json'
    log = json.loads(lp.read_text(encoding='utf-8')) if lp.exists() else {}
    vh = [x for x in (log.get('val_history') or []) if int(x.get('epoch', -1)) != int(args.epoch)]; vh.append(m); vh.sort(key=lambda x: int(x['epoch']))
    best = max(vh, key=lambda x: float(x.get('f1', 0.0)))
    log['val_history'] = vh; log['epochs'] = max(int(log.get('epochs', 0)), int(args.epoch)); log['epochs_completed'] = max(int(log.get('epochs_completed', 0)), int(args.epoch))
    log['best_epoch'] = int(best['epoch']); log['best_val_f1'] = round(float(best['f1']), 4); log['best_val_metrics'] = best
    save_json(log, lp); save_json({'epochs': vh, 'best_epoch': log['best_epoch'], 'best_val_f1': log['best_val_f1'], 'best_val_metrics': best}, results_metrics_dir() / 'epoch_ablation.json')
    if args.copy_best:
        bd = checkpoint_dir(f"vlm_lora_epoch_{log['best_epoch']}"); wd = checkpoint_dir('vlm_lora')
        if bd.exists() and bd != wd: shutil.copytree(bd, wd, dirs_exist_ok=True); print('Synced best ->', wd, flush=True)
    print(f"[Val Epoch {args.epoch}] F1={m['f1']:.4f} | Recall={m['scam_recall']:.4f} | FPR={m['false_positive_rate']:.4f} | Prec={m['precision']:.4f} | Acc={m['accuracy']:.4f} | ValidJSON={m['valid_json_rate']:.4f} | tn={m['tn']} fp={m['fp']} fn={m['fn']} tp={m['tp']}", flush=True)

if __name__ == '__main__':
    main()
