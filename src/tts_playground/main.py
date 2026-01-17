from pocket_tts import TTSModel
import scipy.io.wavfile
import torch
import time

def main():
    text = "Gold Saucer Attendant says: The limited-time event “Any Way the Wind Blows” is now underway in Event Square. All guests are encouraged to participate!"
    sample_file = "samples/Audiobook Man.wav"
    output_file = "output.wav"

    # load model
    start_load = time.perf_counter()
    tts_model = TTSModel.load_model()
    end_load = time.perf_counter()
    print(f"Model loaded in {end_load - start_load:.2f} seconds")

    # cloning
    start_clone = time.perf_counter()
    voice_state = tts_model.get_state_for_audio_prompt(sample_file)
    end_clone = time.perf_counter()
    print(f"Voice cloned in {end_clone - start_clone:.2f} seconds")

    # generation
    start_gen = time.perf_counter()
    audio = tts_model.generate_audio(voice_state, text)
    end_gen = time.perf_counter()
    print(f"Audio generated in {end_gen - start_gen:.2f} seconds")

    # output
    start_gen = time.perf_counter()
    scipy.io.wavfile.write(output_file, tts_model.sample_rate, audio.numpy())
    end_gen = time.perf_counter()
    print(f"Output file written in {end_gen - start_gen:.2f} seconds")

if __name__ == "__main__":
    main()