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
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMMessagesAppendFrame

print("🚀 Starting Pipecat bot...")
print("⏳ Loading models and imports (20 seconds first run only)\n")

logger.info("Loading Silero VAD model...")
from pipecat.audio.vad.silero import SileroVADAnalyzer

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
from pipecat.audio.filters.aic_filter import AICFilter
from pipecat.processors.audio.audio_buffer_processor import AudioBufferProcessor
from pipecat.adapters.schemas.function_schema import FunctionSchema
from pipecat.adapters.schemas.tools_schema import ToolsSchema
from pipecat.frames.frames import TTSUpdateSettingsFrame

logger.info("✅ All components loaded successfully!")

load_dotenv(override=True)


change_language_function = FunctionSchema(
    name="change_language",
    description="Switch language between English and Hindi",
    properties={
        "language": {
            "type": "string",
            "description": "Language to switch to, either 'en' for English or 'hi' for Hindi",
        }
    },
    required=["language"]
)


async def run_bot(transport: BaseTransport, runner_args: RunnerArguments):
    logger.info(f"Starting bot")

    stt = GoogleSTTService(
        location="global",
        credentials=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON"),
        params=GoogleSTTService.InputParams(
            languages=[Language.EN_IN],
            enable_automatic_punctuation=True,
            enable_interim_results=True
        )
    )
    
    tools = ToolsSchema(standard_tools=[change_language_function])
    
    tts = GoogleTTSService(
        voice_id="en-IN-Chirp3-HD-Charon",
        credentials=os.getenv("GOOGLE_SERVICE_ACCOUNT_JSON"),
        params=GoogleTTSService.InputParams(
            language=Language.EN_IN,
        )
    )
    
    # Create audio buffer processor with default settings
    audiobuffer = AudioBufferProcessor(
        num_channels=1,               # 1 for mono, 2 for stereo (user left, bot right)
        enable_turn_audio=False,      # Enable per-turn audio recording
        user_continuous_stream=True,  # User has continuous audio stream
    )
    
    SYSTEM_INSTRUCTION="""You are a friendly AI assistant. Respond naturally and keep your answers conversational.
    DONT EVER RESPOND IN MARKDOWN, always respond in plain text, and don't include any emojis, emoticons, or special characters.
    You can only speak English and Hindi. If the user speaks to you in Hindi, respond in Hindi.
    Use the 'change_language' function to switch languages when the user changes language.
    """

    
    llm = GoogleLLMService(
        api_key=os.getenv("GEMINI_API_KEY"),
        model="gemini-2.5-flash-lite",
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
    
    async def change_language(params):
        logger.info("========= Changing language =========")
        logger.info(f"Language change requested: {params}")
        logger.info("========= Changing language =========")
        language = params.get("language")
        if language not in ["en", "hi"]:
            await params.result_callback(f"Invalid language code: {language}. Use 'en' for English or 'hi' for Hindi.")
            return
        await task.queue_frame(
            TTSUpdateSettingsFrame(params={"language": Language.EN_IN if language == "en" else Language.HI})
        )
        
    llm.register_function("change_language", change_language)

    rtvi = RTVIProcessor(config=RTVIConfig(config=[]))

    pipeline = Pipeline(
        [
            transport.input(),  # Transport user input
            rtvi,  # RTVI processor
            stt,
            context_aggregator.user(),  # User responses
            llm,  # LLM
            tts,  # TTS
            transport.output(),  # Transport bot output
            audiobuffer,
            context_aggregator.assistant(),  # Assistant spoken responses
        ]
    )

    task = PipelineTask(
        pipeline,
        params=PipelineParams(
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
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.5)),
        ),
        "webrtc": lambda: TransportParams(
            audio_in_filter=AICFilter(),
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.5)),
        ),
    }

    transport = await create_transport(runner_args, transport_params)

    await run_bot(transport, runner_args)


if __name__ == "__main__":
    from pipecat.runner.run import main

    main()
