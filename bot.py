#
# Copyright (c) 2024–2025, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Pipecat Quickstart Example.

The example runs a simple voice AI bot that you can connect to using your
browser and speak with it. You can also deploy this bot to Pipecat Cloud.

Required AI services:
- Deepgram (Speech-to-Text)
- OpenAI (LLM)
- Cartesia (Text-to-Speech)

Run the bot using::

    uv run bot.py
"""

import os
import datetime
import wave
from dotenv import load_dotenv
from loguru import logger
from pipecat.frames.frames import LLMMessagesAppendFrame

print("🚀 Starting Pipecat bot...")
print("⏳ Loading models and imports (20 seconds first run only)\n")

logger.info("Loading Silero VAD model...")
from pipecat.audio.vad.silero import SileroVADAnalyzer
import asyncio
logger.info("✅ Silero VAD model loaded")
logger.info("Loading pipeline components...")
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
from pipecat.processors.aggregators.openai_llm_context import OpenAILLMContext
from pipecat.processors.frameworks.rtvi import RTVIConfig, RTVIObserver, RTVIProcessor
from pipecat.runner.types import RunnerArguments
from pipecat.runner.utils import create_transport
from pipecat.services.google.stt import GoogleSTTService
from pipecat.services.google.tts import GoogleTTSService, GoogleHttpTTSService
from pipecat.services.google.llm import GoogleLLMService
from pipecat.transports.base_transport import BaseTransport, TransportParams
from pipecat.transports.services.daily import DailyParams
from pipecat.transcriptions.language import Language
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import TTSUpdateSettingsFrame
from pipecat.services.gemini_multimodal_live.gemini import (
    GeminiMultimodalLiveLLMService,
    InputParams,
    GeminiMultimodalModalities
)
from pipecat.frames.frames import ( 
    EndFrame,
    TTSSpeakFrame
)


SYSTEM_INSTRUCTION="""
You are a friendly AI assistant. Respond naturally and keep your answers conversational.
DONT EVER RESPOND IN MARKDOWN, always respond in plain text, and don't include any emojis, emoticons, or special characters.
You can only speak English and Hindi. If the user speaks to you in Hindi, respond in Hindi.
Use `hangup` function to end the conversation politely when appropriate.
"""


logger.info("✅ All components loaded successfully!")

load_dotenv(override=True)


hangup_schema = FunctionSchema(
    name="hangup",
    description="End the conversation",
    properties={
        "reason": {
            "type": "string",
            "description": "The reason for ending the conversation",
        }
    },
    required=["language"]
)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info(f"Starting bot")
    
    tools = ToolsSchema(standard_tools=[hangup_schema])
    
    # Create audio buffer processor with default settings
    audiobuffer = AudioBufferProcessor(
        num_channels=1,               # 1 for mono, 2 for stereo (user left, bot right)
        enable_turn_audio=False,      # Enable per-turn audio recording
        user_continuous_stream=True,  # User has continuous audio stream
    )

        
    llm = GeminiMultimodalLiveLLMService(
        api_key=os.getenv("GEMINI_API_KEY"),
        voice_id="Zephyr",
        params=InputParams(
            temperature=0.7,                            
            language=Language.EN_IN,
            modalities=GeminiMultimodalModalities.AUDIO
        ),
        system_instruction=SYSTEM_INSTRUCTION,
    )

    messages = [
        {
            "role": "system",
            "content": SYSTEM_INSTRUCTION
        },
    ]

    context = OpenAILLMContext(messages, tools=tools)
    context_aggregator = llm.create_context_aggregator(context)
    
    async def hangup(params):
        logger.info("========= Hanging up the call =========")
        await params.result_callback("Hanging up the call. Goodbye!")
        await asyncio.sleep(1)
        await task.queue_frames([EndFrame()])
    llm.register_function("hangup", hangup)

    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            rtvi,  # RTVI processor
            # stt,
            context_aggregator.user(),  # User responses
            llm,  # LLM
            # tts,  # TTS
            transport.output(),  # Transport bot output
            audiobuffer,
            context_aggregator.assistant(),  # Assistant spoken responses
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
        observers=[RTVIObserver(rtvi)],
    )

    @transport.event_handler("on_client_connected")
    async def on_client_connected(transport, client):
        logger.info(f"Client connected")
        # Kick off the conversation.
        messages.append({"role": "system", "content": "Say hello and briefly introduce yourself."})
        await audiobuffer.start_recording()
        # await task.queue_frames([LLMRunFrame()])
        await task.queue_frames([LLMMessagesAppendFrame(messages, run_llm=True)])

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(transport, client):
        logger.info(f"Client disconnected")
        await task.cancel()

    @audiobuffer.event_handler("on_audio_data")
    async def on_audio_data(buffer, audio, sample_rate, num_channels):
        # Save or process the composite audio
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"recordings/conversation_{timestamp}.wav"

        # Create the WAV file
        with wave.open(filename, "wb") as wf:
            wf.setnchannels(num_channels)
            wf.setsampwidth(2)  # 16-bit audio
            wf.setframerate(sample_rate)
            wf.writeframes(audio)

        logger.info(f"Saved recording to {filename}")

    runner = PipelineRunner(handle_sigint=runner_args.handle_sigint)

    await runner.run(task)


async def bot(runner_args: RunnerArguments):
    """Main bot entry point for the bot starter."""

    transport_params = {
        "daily": lambda: DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        ),
        "webrtc": lambda: TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        ),
    }

    transport = await create_transport(runner_args, transport_params)

    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
