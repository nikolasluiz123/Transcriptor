import queue
import signal
import threading
import time
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transcritor.models.domain import AudioCaptureResult


class DualChannelRecorder:
    """Captura simultaneamente microfone e WASAPI Loopback do fone com sincronizacao temporal."""

    def __init__(self, frames_per_buffer: int = 1024, silence_threshold_sec: float = 0.1) -> None:
        self._frames_per_buffer = frames_per_buffer
        self._silence_threshold_sec = silence_threshold_sec

    @staticmethod
    def calculate_missing_frames(
        delta_t: float, sample_rate: int, frames_received: int
    ) -> int:
        expected_frames = round(delta_t * sample_rate)
        return max(0, expected_frames - frames_received)

    @staticmethod
    def _find_wasapi_devices(pa: Any) -> tuple[dict[str, Any], dict[str, Any]]:
        import pyaudiowpatch as pyaudio

        wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        mic_info = pa.get_device_info_by_index(int(wasapi_info["defaultInputDevice"]))
        default_speakers = pa.get_device_info_by_index(
            int(wasapi_info["defaultOutputDevice"])
        )

        if default_speakers.get("isLoopbackDevice", False):
            loopback_info = default_speakers
        else:
            loopback_info = None
            speaker_name = str(default_speakers.get("name", ""))
            for loopback in pa.get_loopback_device_info_generator():
                if speaker_name in str(loopback.get("name", "")):
                    loopback_info = loopback
                    break
            if loopback_info is None:
                raise RuntimeError(
                    f"Dispositivo WASAPI Loopback nao encontrado para: {speaker_name}"
                )

        return mic_info, loopback_info

    @staticmethod
    def _open_input_stream(
        pa: Any,
        device_info: dict[str, Any],
        frames_per_buffer: int,
        packet_queue: queue.SimpleQueue[tuple[float, bytes]],
        stop_event: threading.Event,
    ) -> tuple[Any, int, int, int]:
        import pyaudiowpatch as pyaudio

        sample_rate = int(device_info["defaultSampleRate"])
        channels = max(1, min(2, int(device_info.get("maxInputChannels", 1))))
        sample_width = pa.get_sample_size(pyaudio.paInt16)

        def _callback(
            in_data: bytes | None,
            frame_count: int,
            time_info: dict[str, float],
            status_flags: int,
        ) -> tuple[None, int]:
            if in_data:
                packet_queue.put((time.perf_counter(), in_data))
            flag = pyaudio.paComplete if stop_event.is_set() else pyaudio.paContinue
            return (None, flag)

        stream = pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=sample_rate,
            input=True,
            input_device_index=int(device_info["index"]),
            frames_per_buffer=frames_per_buffer,
            stream_callback=_callback,
            start=False,
        )
        return stream, sample_rate, channels, sample_width

    @staticmethod
    def _close_stream_safely(stream: Any | None) -> None:
        if stream is None:
            return
        try:
            if stream.is_active():
                stream.stop_stream()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def _write_channel_loop(
        self,
        output_path: Path,
        sample_rate: int,
        channels: int,
        sample_width: int,
        packet_queue: queue.SimpleQueue[tuple[float, bytes]],
        stop_event: threading.Event,
        files_ready_barrier: threading.Barrier,
        stream_started_event: threading.Event,
        start_time_box: list[float],
        compensate_silence: bool,
        errors: list[BaseException],
    ) -> None:
        bytes_per_frame = channels * sample_width
        try:
            with wave.open(str(output_path), "wb") as wav_file:
                wav_file.setnchannels(channels)
                wav_file.setsampwidth(sample_width)
                wav_file.setframerate(sample_rate)

                files_ready_barrier.wait(timeout=10.0)
                if not stream_started_event.wait(timeout=10.0):
                    raise TimeoutError("Timeout aguardando inicio da gravacao.")

                t0 = start_time_box[0]
                last_packet_time = t0

                while not stop_event.is_set() or not packet_queue.empty():
                    try:
                        pkt_time, data = packet_queue.get(timeout=0.05)
                    except queue.Empty:
                        continue

                    if compensate_silence:
                        delta_t = pkt_time - last_packet_time
                        if delta_t > self._silence_threshold_sec:
                            frames_received = len(data) // bytes_per_frame
                            missing_frames = self.calculate_missing_frames(
                                delta_t, sample_rate, frames_received
                            )
                            if missing_frames > 0:
                                wav_file.writeframes(
                                    b"\x00" * (missing_frames * bytes_per_frame)
                                )
                        last_packet_time = pkt_time

                    wav_file.writeframes(data)

                if compensate_silence:
                    trailing_dt = time.perf_counter() - last_packet_time
                    if trailing_dt > self._silence_threshold_sec:
                        trailing_frames = round(trailing_dt * sample_rate)
                        if trailing_frames > 0:
                            wav_file.writeframes(
                                b"\x00" * (trailing_frames * bytes_per_frame)
                            )
        except BaseException as exc:
            errors.append(exc)
            stop_event.set()
            try:
                files_ready_barrier.abort()
            except Exception:
                pass

    def record_until_interrupt(
        self,
        audio_dir: Path,
        on_tick: Callable[[float], None] | None = None,
    ) -> AudioCaptureResult:
        import pyaudiowpatch as pyaudio

        audio_dir.mkdir(parents=True, exist_ok=True)
        raw_mic_path = audio_dir / "raw_mic.wav"
        raw_headphone_path = audio_dir / "raw_fone.wav"

        pa = pyaudio.PyAudio()
        mic_stream = None
        phone_stream = None
        try:
            mic_info, loopback_info = self._find_wasapi_devices(pa)
            mic_device_name = str(mic_info.get("name", "Microfone"))
            headphone_device_name = str(loopback_info.get("name", "Fone Loopback"))

            stop_event = threading.Event()
            files_ready_barrier = threading.Barrier(3)
            stream_started_event = threading.Event()
            start_time_box: list[float] = []
            errors: list[BaseException] = []

            mic_queue: queue.SimpleQueue[tuple[float, bytes]] = queue.SimpleQueue()
            phone_queue: queue.SimpleQueue[tuple[float, bytes]] = queue.SimpleQueue()

            mic_stream, mic_sample_rate, mic_channels, mic_width = (
                self._open_input_stream(
                    pa, mic_info, self._frames_per_buffer, mic_queue, stop_event
                )
            )
            phone_stream, headphone_sample_rate, phone_channels, phone_width = (
                self._open_input_stream(
                    pa, loopback_info, self._frames_per_buffer, phone_queue, stop_event
                )
            )

            mic_thread = threading.Thread(
                target=self._write_channel_loop,
                args=(
                    raw_mic_path,
                    mic_sample_rate,
                    mic_channels,
                    mic_width,
                    mic_queue,
                    stop_event,
                    files_ready_barrier,
                    stream_started_event,
                    start_time_box,
                    False,
                    errors,
                ),
                name="recorder-mic",
                daemon=True,
            )
            phone_thread = threading.Thread(
                target=self._write_channel_loop,
                args=(
                    raw_headphone_path,
                    headphone_sample_rate,
                    phone_channels,
                    phone_width,
                    phone_queue,
                    stop_event,
                    files_ready_barrier,
                    stream_started_event,
                    start_time_box,
                    True,
                    errors,
                ),
                name="recorder-fone",
                daemon=True,
            )

            previous_sigint = signal.getsignal(signal.SIGINT)

            def _handle_sigint(signum: int, frame: Any) -> None:
                stop_event.set()

            signal.signal(signal.SIGINT, _handle_sigint)
            try:
                mic_thread.start()
                phone_thread.start()

                files_ready_barrier.wait(timeout=10.0)
                start_time_box.append(time.perf_counter())
                mic_stream.start_stream()
                phone_stream.start_stream()
                stream_started_event.set()

                started_at = start_time_box[0]
                while not stop_event.is_set():
                    if errors:
                        stop_event.set()
                        break
                    if on_tick is not None:
                        on_tick(time.perf_counter() - started_at)
                    time.sleep(0.25)
            except KeyboardInterrupt:
                stop_event.set()
            except threading.BrokenBarrierError:
                stop_event.set()
            finally:
                stop_event.set()
                stream_started_event.set()
                signal.signal(signal.SIGINT, previous_sigint)
                self._close_stream_safely(mic_stream)
                self._close_stream_safely(phone_stream)
                mic_thread.join(timeout=10.0)
                phone_thread.join(timeout=10.0)

            if errors:
                raise RuntimeError(f"Erro durante gravacao: {errors[0]}") from errors[0]

            duration_seconds = (
                time.perf_counter() - start_time_box[0] if start_time_box else 0.0
            )
            return AudioCaptureResult(
                raw_mic_path=raw_mic_path,
                raw_headphone_path=raw_headphone_path,
                mic_sample_rate=mic_sample_rate,
                headphone_sample_rate=headphone_sample_rate,
                duration_seconds=round(duration_seconds, 2),
                mic_device_name=mic_device_name,
                headphone_device_name=headphone_device_name,
            )
        finally:
            self._close_stream_safely(mic_stream)
            self._close_stream_safely(phone_stream)
            pa.terminate()
