"""Continuous rigid-body timeline and streaming H.264 export.

Movie calls require explicit checkpoint approval flags. Static frames and timing
benchmarks are allowed before those approvals.
"""
from pathlib import Path
import json
import re
import subprocess
import time
import numpy as np
import imageio.v2 as imageio
import imageio_ffmpeg
from PIL import Image
from tqdm.auto import tqdm
from src.structure_utils import write_json


def smooth(x):
    x=float(np.clip(x,0,1))
    return x*x*(3-2*x)


def timeline(t,cfg):
    if any(p<=0 for p in cfg.phases) or not 0<=cfg.final_hold<cfg.phases[-1]:
        raise ValueError('Phase durations must be positive and hold shorter than final phase.')
    t=float(np.clip(t,0,cfg.duration))
    a,b,c,d=np.cumsum(cfg.phases)
    # Decelerate into the optional final hold with continuous angular velocity.
    end=cfg.duration-cfg.final_hold
    ramp=min(1.0,end)
    if t<end-ramp: spin=t
    elif t<end:
        u=(t-(end-ramp))/ramp
        spin=end-ramp+ramp*(u-u**3+0.5*u**4)
    else: spin=end-0.5*ramp
    return dict(angle=spin*cfg.rotation_degrees_per_second*cfg.rotation_direction,
                spread=1-smooth((t-a)/(b-a)),
                highlight=smooth((t-b)/cfg.highlight_seconds),
                zoom=smooth((t-c)/(end-c)),
                opacity=cfg.opacity+(cfg.close_opacity-cfg.opacity)*smooth((t-c)/(end-c)))


def representative_frames(scene,times=(0,5,9,12,15,20,25)):
    paths=[]
    for t in times:
        path=Path(f'output/previews/timeline_{t:02g}s.png')
        Image.fromarray(scene.frame(t)).save(path); paths.append(path)
    Image.fromarray(scene.frame(scene.cfg.duration)).save('output/previews/final_frame.png')
    return paths


def benchmark(scene,n=8):
    scene.frame(0)
    start=time.perf_counter()
    for t in np.linspace(0,scene.cfg.duration,n): scene.frame(float(t))
    average=(time.perf_counter()-start)/n
    info=dict(seconds_per_frame=average,frames=n,resolution=scene.resolution,
              estimated_final_minutes=average*scene.cfg.duration*scene.cfg.fps/60,
              backend=scene.backend,includes='render, readback, labels; excludes encoding',
              limitations='P-SEA approximates secondary structure. Splined display ribbons; no ray tracing. Transparent overlap can obscure detail.')
    write_json('output/analysis/rendering_benchmark.json',info)
    return info


def validate_movie(path,resolution,fps,duration,write_metadata=True):
    """Probe actual stream and decode selected frames using bundled FFmpeg."""
    path=Path(path)
    if not path.exists() or path.stat().st_size<1024:
        raise ValueError('Movie missing or unexpectedly small.')
    exe=imageio_ffmpeg.get_ffmpeg_exe()
    probe=subprocess.run([exe,'-hide_banner','-i',str(path)],capture_output=True,text=True)
    info=probe.stderr
    if 'Video: h264' not in info or 'yuv420p' not in info:
        raise ValueError('Expected H.264 / yuv420p video stream.')
    if f'{resolution[0]}x{resolution[1]}' not in info:
        raise ValueError('Unexpected movie resolution.')
    match=re.search(r'(\d+(?:\.\d+)?) fps',info)
    if not match or abs(float(match[1])-fps)>.01: raise ValueError('Unexpected fps.')
    stamp=re.search(r'Duration: (\d+):(\d+):(\d+(?:\.\d+)?)',info)
    actual=int(stamp[1])*3600+int(stamp[2])*60+float(stamp[3]) if stamp else -1
    if abs(actual-duration)>1/fps+.02: raise ValueError('Unexpected duration.')
    for t in [0,duration/2,max(0,duration-1/fps)]:
        result=subprocess.run([exe,'-v','error','-ss',str(t),'-i',str(path),'-frames:v','1',
                               '-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True)
        if result.returncode or len(result.stdout)!=resolution[0]*resolution[1]*3:
            raise ValueError(f'Decoding failed at {t} seconds.')
    summary=dict(path=str(path),bytes=path.stat().st_size,resolution=resolution,fps=fps,
                 duration=actual,codec='h264',pixel_format='yuv420p',representative_frames_decoded=3)
    if write_metadata:write_json(path.with_suffix('.validation.json'),summary)
    return summary


def render_movie(analysis,geometry,cfg,preview=True,debug=False):
    if preview and not cfg.preview_approved:
        raise PermissionError('Review static PNGs first, then explicitly set cfg.preview_approved=True.')
    if not preview and not cfg.final_approved:
        raise PermissionError('Review preview movie first, then explicitly set cfg.final_approved=True.')
    from src.rendering import MolecularScene
    resolution=(960,540) if preview else cfg.resolution
    fps=15 if preview else cfg.fps
    path=Path('output/movies')/(cfg.preview_filename if preview else cfg.filename)
    path.parent.mkdir(parents=True,exist_ok=True)
    scene=MolecularScene(analysis,geometry,cfg,resolution)
    frames=round(cfg.duration*fps)
    if any(n%2 for n in resolution): raise ValueError('yuv420p requires even frame dimensions.')
    # macro_block_size=1 preserves the explicitly requested 960x540 dimensions.
    try:
        with imageio.get_writer(path,format='FFMPEG',mode='I',fps=fps,codec='libx264',pixelformat='yuv420p',
                 macro_block_size=1,ffmpeg_log_level='error',
                 output_params=['-crf','20' if preview else '17','-preset','medium','-movflags','+faststart','-an']) as writer:
            for i in tqdm(range(frames),desc='Preview' if preview else 'Final movie'):
                t=cfg.duration*i/max(1,frames-1)
                frame=scene.frame(t); writer.append_data(frame)
                if debug and i in (0,frames//2,frames-1):
                    Image.fromarray(frame).save(f'output/previews/debug_{i:04d}.png')
    finally:
        scene.close()
    return validate_movie(path,resolution,fps,cfg.duration)
