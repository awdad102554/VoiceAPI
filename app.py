from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect, Query, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
import asyncio
import logging
from pydantic import BaseModel, Field
import uvicorn
from voiceapi.tts import TTSResult, start_tts_stream, TTSStream
from voiceapi.asr import start_asr_stream, ASRStream, ASRResult, process_asr_file
import logging
import argparse
import os
import soundfile as sf
import io
import numpy as np
from scipy.signal import resample
from typing import List, Optional
import time
import copy

app = FastAPI()
logger = logging.getLogger(__file__)


@app.websocket("/asr")
async def websocket_asr(websocket: WebSocket,
                        samplerate: int = Query(16000, title="Sample Rate",
                                                description="The sample rate of the audio."),):
    await websocket.accept()

    asr_stream: Optional[ASRStream] = None
    task_recv: Optional[asyncio.Task] = None
    task_send: Optional[asyncio.Task] = None
    stop_flag: Optional[asyncio.Event] = asyncio.Event()

    def is_websocket_closed() -> bool:
        """检查WebSocket是否已关闭（兼容各版本）"""
        try:
            return websocket.client_state.value == 3
        except AttributeError:
            return getattr(websocket, 'closed', True)

    try:
        asr_stream = await start_asr_stream(samplerate, args)
        if not asr_stream:
            logger.error("failed to start ASR stream")
            if not is_websocket_closed():
                await websocket.close(code=1011)
            return

        async def task_recv_pcm():
            while not stop_flag.is_set():
                try:
                    pcm_bytes = await asyncio.wait_for(websocket.receive_bytes(), timeout=30.0)
                    if not pcm_bytes:
                        continue
                    await asr_stream.write(pcm_bytes)
                except asyncio.TimeoutError:
                    if not stop_flag.is_set():
                        try:
                            await websocket.send_json({"type": "heartbeat", "message": "ping"})
                        except Exception:
                            pass
                    continue
                except WebSocketDisconnect:
                    break

        async def task_send_result():
            while not stop_flag.is_set():
                try:
                    result: ASRResult = await asyncio.wait_for(asr_stream.read(), timeout=1.0)
                    if not result or stop_flag.is_set():
                        break
                    if not is_websocket_closed():
                        await websocket.send_json(result.to_dict())
                except asyncio.TimeoutError:
                    continue
                except Exception as e:
                    logger.error(f"send result error: {e}")
                    break

        task_recv = asyncio.create_task(task_recv_pcm())
        task_send = asyncio.create_task(task_send_result())
        await asyncio.gather(task_recv, task_send)

    except WebSocketDisconnect:
        logger.info("asr: client disconnected")
    except Exception as e:
        logger.error(f"asr websocket error: {e}", exc_info=True)
    finally:
        # 停止所有任务
        stop_flag.set()
        
        # 取消并等待子任务
        for task in [task_recv, task_send]:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        
        # 关闭ASR流
        if asr_stream:
            await asr_stream.close()
        
        # 安全关闭WebSocket（仅当未关闭时）
        if not is_websocket_closed():
            try:
                await websocket.close()
            except Exception:
                pass


@app.websocket("/tts")
async def websocket_tts(websocket: WebSocket,
                        samplerate: int = Query(16000,
                                                title="Sample Rate",
                                                description="The sample rate of the generated audio."),
                        interrupt: bool = Query(True,
                                                title="Interrupt",
                                                description="Interrupt the current TTS stream when a new text is received."),
                        sid: int = Query(0,
                                         title="Speaker ID",
                                         description="The ID of the speaker to use for TTS."),
                        chunk_size: int = Query(1024,
                                                title="Chunk Size",
                                                description="The size of the chunk to send to the client."),
                        speed: float = Query(1.0,
                                             title="Speed",
                                             description="The speed of the generated audio."),
                        split: bool = Query(True,
                                            title="Split",
                                            description="Split the text into sentences.")):

    await websocket.accept()
    tts_stream: Optional[TTSStream] = None
    task_recv: Optional[asyncio.Task] = None
    task_send: Optional[asyncio.Task] = None

    try:
        stop_flag = asyncio.Event()

        async def task_recv_text():
            nonlocal tts_stream
            try:
                while not stop_flag.is_set():
                    try:
                        text = await asyncio.wait_for(websocket.receive_text(), timeout=1.0)
                        if not text:
                            break

                        if interrupt or not tts_stream:
                            if tts_stream:
                                await tts_stream.close()
                                logger.info("tts: stream interrupted")

                            tts_stream = await start_tts_stream(sid, samplerate, speed, args)
                            if not tts_stream:
                                logger.error("tts: failed to allocate tts stream")
                                stop_flag.set()
                                await websocket.close(code=1011)
                                return
                        logger.info(f"tts: received: {text} (split={split})")
                        await tts_stream.write(text, split)
                    except asyncio.TimeoutError:
                        continue
                    except WebSocketDisconnect:
                        break
            finally:
                stop_flag.set()

        async def task_send_pcm():
            nonlocal tts_stream
            try:
                # 等待TTS流初始化（带超时）
                while not stop_flag.is_set() and not tts_stream:
                    await asyncio.sleep(0.1)

                while not stop_flag.is_set() and tts_stream:
                    try:
                        result: TTSResult = await asyncio.wait_for(tts_stream.read(), timeout=1.0)
                        if not result or stop_flag.is_set():
                            break

                        if result.finished:
                            await websocket.send_json(result.to_dict())
                        else:
                            for i in range(0, len(result.pcm_bytes), chunk_size):
                                if stop_flag.is_set():
                                    break
                                await websocket.send_bytes(result.pcm_bytes[i:i+chunk_size])
                    except asyncio.TimeoutError:
                        continue
                    except Exception as e:
                        logger.error(f"send pcm error: {e}")
                        break
            finally:
                stop_flag.set()

        task_recv = asyncio.create_task(task_recv_text())
        task_send = asyncio.create_task(task_send_pcm())
        await asyncio.gather(task_recv, task_send)

    except WebSocketDisconnect:
        logger.info("tts: client disconnected")
    except Exception as e:
        logger.error(f"tts websocket error: {e}", exc_info=True)
    finally:
        # 清理TTS资源（同ASR逻辑）
        if 'stop_flag' in locals():
            stop_flag.set()
        
        if task_recv and not task_recv.done():
            task_recv.cancel()
            try:
                await task_recv
            except asyncio.CancelledError:
                pass
        
        if task_send and not task_send.done():
            task_send.cancel()
            try:
                await task_send
            except asyncio.CancelledError:
                pass
        
        if tts_stream:
            await tts_stream.close()
        
        if not websocket.client_state.value == 3:
            await websocket.close()


class TTSRequest(BaseModel):
    text: str = Field(..., title="Text",
                      description="The text to be converted to speech.",
                      examples=["Hello, world!"])
    sid: int = Field(0, title="Speaker ID",
                     description="The ID of the speaker to use for TTS.")
    samplerate: int = Field(16000, title="Sample Rate",
                            description="The sample rate of the generated audio.")
    speed: float = Field(1.0, title="Speed",
                         description="The speed of the generated audio.")


@app.post("/tts",
          description="Generate speech audio from text.",
          response_class=StreamingResponse, responses={200: {"content": {"audio/wav": {}}}})
async def tts_generate(req: TTSRequest):
    if not req.text:
        raise HTTPException(status_code=400, detail="text is required")

    tts_stream = await start_tts_stream(req.sid, req.samplerate, req.speed, args)
    if not tts_stream:
        raise HTTPException(
            status_code=500, detail="failed to start TTS stream")

    r = await tts_stream.generate(req.text)
    return StreamingResponse(r, media_type="audio/wav")


@app.post("/upload",
          description="Upload an audio file and save it to server.",
          responses={200: {"description": "File upload success"}})
async def upload_audio_file(file: UploadFile = File(...)):
    """上传音频文件并保存到服务器"""
    import uuid
    import os
    from datetime import datetime
    
    # 确保上传目录存在
    upload_dir = "uploads"
    if not os.path.exists(upload_dir):
        os.makedirs(upload_dir)
    
    # 生成唯一文件名
    original_filename = file.filename
    file_ext = os.path.splitext(original_filename)[1] or ".wav"
    unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}{file_ext}"
    file_path = os.path.join(upload_dir, unique_filename)
    
    try:
        # 读取文件内容并保存
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
        
        # 返回成功信息
        return {
            "success": True,
            "filename": unique_filename,
            "original_filename": original_filename,
            "file_path": file_path,
            "size": len(content),
            "message": "文件上传成功"
        }
    except Exception as e:
        logger.error(f"上传文件失败: {e}")
        return {
            "success": False,
            "error": str(e),
            "message": "文件上传失败"
        }


@app.get("/download/{filename}",
         description="下载上传的音频文件",
         responses={200: {"description": "文件下载成功"},
                    404: {"description": "文件不存在"}})
async def download_audio_file(filename: str):
    """下载上传的音频文件"""
    import os
    from fastapi.responses import FileResponse
    
    # 确保文件路径安全，防止目录遍历攻击
    safe_filename = os.path.basename(filename)
    file_path = os.path.join("uploads", safe_filename)
    
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="文件不存在")
    
    # 返回文件，设置媒体类型为audio/wav，但实际可能是其他音频格式
    # 根据文件扩展名设置Content-Type
    import mimetypes
    content_type, _ = mimetypes.guess_type(file_path)
    if not content_type:
        content_type = "application/octet-stream"
    
    return FileResponse(
        file_path,
        media_type=content_type,
        filename=safe_filename
    )


@app.post("/asr_file",
          description="Transcribe an uploaded audio file and return timestamped segments.",
          responses={200: {"description": "Transcription results with timestamps"}})
async def asr_file_endpoint(file: UploadFile = File(...),
                            samplerate: int = Query(16000, description="Target sample rate for processing"),
                            use_int8: bool = Query(False, description="Use the SenseVoice int8 model for offline ASR")):
    if not file.filename.lower().endswith(('.mp3', '.wav', '.ogg')):
        raise HTTPException(status_code=400, detail="Unsupported file format. Currently supports wav and ogg.")
    start_time = time.time()
    file_data = await file.read()
    
    try:
        data, sr = sf.read(io.BytesIO(file_data))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read audio file: {str(e)}")

    if sr != samplerate:
        target_samples = int(data.shape[0] * samplerate / sr)
        data = resample(data, target_samples, axis=0)

    if data.ndim == 1:
        channels = [(0, data)]
    else:
        channels = [(idx, data[:, idx]) for idx in range(data.shape[1])]

    selected_args = args
    if use_int8:
        selected_args = copy.copy(args)
        selected_args.asr_model = 'sensevoice-int8'

    all_results: List[ASRResult] = []
    for channel_idx, channel_samples in channels:
        channel_results = await process_asr_file(np.asarray(channel_samples, dtype=np.float32), samplerate, selected_args, channel=channel_idx)
        all_results.extend(channel_results)

    all_results.sort(key=lambda r: (r.start, r.channel or 0))
    for idx, result in enumerate(all_results):
        result.idx = idx

    elapsed = time.time() - start_time
    audio_duration = float(data.shape[0]) / samplerate if samplerate > 0 else None
    rtf = (elapsed / audio_duration) if audio_duration and audio_duration > 0 else None

    return {
        "elapsed": elapsed,
        "data_length": len(file_data),
        "audio_duration": audio_duration,
        "rtf": rtf,
        "asr_model": selected_args.asr_model,
        "segments": [r.to_dict() for r in all_results]
    }


if __name__ == "__main__":
    models_root = './models'

    for d in ['.', '..', '../..']:
        if os.path.isdir(f'{d}/models'):
            models_root = f'{d}/models'
            break

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000, help="port number")
    parser.add_argument("--addr", type=str,
                        default="0.0.0.0", help="serve address")

    parser.add_argument("--asr-provider", type=str,
                        default="cuda", help="asr provider, cpu or cuda")
    parser.add_argument("--tts-provider", type=str,
                        default="cuda", help="tts provider, cpu or cuda")

    parser.add_argument("--threads", type=int, default=4,
                        help="number of threads")

    parser.add_argument("--models-root", type=str, default=models_root,
                        help="model root directory")

    parser.add_argument("--asr-model", type=str, default='sensevoice',
                        help="ASR model name: zipformer-bilingual, sensevoice, sensevoice-int8, paraformer-trilingual, paraformer-en, fireredasr")

    parser.add_argument("--asr-lang", type=str, default='zh',
                        help="ASR language, zh, en, ja, ko, yue")

    parser.add_argument("--tts-model", type=str, default='vits-zh-hf-theresa',
                        help="TTS model name: vits-zh-hf-theresa, vits-melo-tts-zh_en, kokoro-multi-lang-v1_0")

    args = parser.parse_args()

    if args.tts_model == 'vits-melo-tts-zh_en' and args.tts_provider == 'cuda':
        logger.warning(
            "vits-melo-tts-zh_en does not support CUDA fallback to CPU")
        args.tts_provider = 'cpu'

    app.mount("/", app=StaticFiles(directory="./assets", html=True), name="assets")

    logging.basicConfig(format='%(levelname)s: %(asctime)s %(name)s:%(lineno)s %(message)s',
                        level=logging.INFO)
    uvicorn.run(app, host=args.addr, port=args.port)
