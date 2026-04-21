"""WebSocket client that streams a WAV file to the AMD server in real time."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import websockets

from audio_stream import encode_ws_audio_message, stream_wav_chunks


async def run_client(url: str, wav_path: str, chunk_ms: int, realtime: bool) -> None:
    async with websockets.connect(url, max_size=2**20) as websocket:
        receive_task = asyncio.create_task(receive_messages(websocket))

        async for chunk in stream_wav_chunks(wav_path, chunk_ms=chunk_ms, realtime=realtime):
            await websocket.send(encode_ws_audio_message(chunk.pcm16))

        await websocket.send(json.dumps({"event": "end"}))
        await receive_task


async def receive_messages(websocket) -> None:
    async for raw in websocket:
        payload = json.loads(raw)
        print(json.dumps(payload, indent=2))
        if payload.get("type") == "final":
            break


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream a WAV file to the AMD WebSocket API.")
    parser.add_argument("--url", default="ws://127.0.0.1:8000/ws/amd", help="WebSocket endpoint")
    parser.add_argument("--wav", required=True, help="Path to a 16-bit WAV file")
    parser.add_argument("--chunk-ms", type=int, default=20, help="Streaming chunk size in milliseconds")
    parser.add_argument("--no-realtime", action="store_true", help="Send chunks as fast as possible")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    asyncio.run(run_client(args.url, args.wav, args.chunk_ms, realtime=not args.no_realtime))


if __name__ == "__main__":
    main()
