import pygame
import numpy as np
import librosa
import random
import math
import pyaudio

# --- Configuration ---
WIDTH, HEIGHT = 1280, 720
BLACK = (0, 0, 0)
FFT_BINS = 512
SAMPLE_RATE = 44100
CHUNK_SIZE = 2048


def clamp_int(v, lo, hi):
    return max(lo, min(hi, int(v)))


# === VISUAL CLASSES ===
class Star:
    def __init__(self):
        self.x = random.randint(0, WIDTH)
        self.y = random.randint(0, HEIGHT)
        self.size = random.uniform(0.5, 2.0)
        self.base_alpha = random.randint(50, 150)
        self.twinkle_speed = random.uniform(0.01, 0.05)
        self.twinkle_phase = random.uniform(0, 2 * math.pi)

    def draw(self, screen, volume):
        alpha = self.base_alpha + (math.sin(self.twinkle_phase) * 50) + (volume * 300)
        alpha = clamp_int(alpha, 0, 255)
        w = max(2, int(self.size * 2))
        radius = max(1, int(self.size))
        star_surf = pygame.Surface((w, w), pygame.SRCALPHA)
        pygame.draw.circle(star_surf, (255, 255, 255, alpha), (w // 2, w // 2), radius)
        screen.blit(star_surf, (int(self.x - radius), int(self.y - radius)))
        self.twinkle_phase += self.twinkle_speed


class Sparkle:
    def __init__(self, x, y, color):
        self.x = float(x)
        self.y = float(y)
        self.color = tuple(int(c) for c in color)
        self.lifespan = 60
        self.size = random.uniform(2, 5)
        self.vx = random.uniform(-1, 1)
        self.vy = random.uniform(-1, 1)

    def update(self):
        self.x += self.vx
        self.y += self.vy
        self.lifespan -= 1
        self.size *= 0.95

    def draw(self, screen):
        if self.lifespan > 0:
            alpha = clamp_int(255 * (self.lifespan / 60.0), 0, 255)
            color_with_alpha = self.color + (alpha,)
            w = max(2, int(self.size * 2))
            sparkle_surf = pygame.Surface((w, w), pygame.SRCALPHA)
            radius = max(1, int(self.size))
            pygame.draw.circle(sparkle_surf, color_with_alpha, (w // 2, w // 2), radius)
            screen.blit(sparkle_surf, (int(self.x - radius), int(self.y - radius)))


class Flower:
    def __init__(self, x, y, base_color):
        self.x = float(x)
        self.y = float(y)
        self.base_color = tuple(int(c) for c in base_color)
        self.num_petals = random.randint(5, 8)
        self.current_radius = 0.0
        self.target_radius = 0.0
        self.angle = random.uniform(0, 360)
        self.lifespan = 999999  # persistent flower
        self.is_alive = True

    def update(self, volume):
        # target radius is proportional to volume
        self.target_radius = 50 + volume * 300
        # smooth interpolation toward target
        self.current_radius += (self.target_radius - self.current_radius) * 0.2

    def draw(self, screen):
        angle_step = 360.0 / self.num_petals
        alpha = 255
        for i in range(self.num_petals):
            angle_deg = self.angle + i * angle_step
            angle_rad = math.radians(angle_deg)
            px = self.x + math.cos(angle_rad) * self.current_radius * 0.6
            py = self.y + math.sin(angle_rad) * self.current_radius * 0.6
            petal_width = max(2, int(self.current_radius / 2.0))
            petal_height = max(2, int(self.current_radius / 1.5))
            petal_surf = pygame.Surface((petal_width, petal_height), pygame.SRCALPHA)
            color_with_alpha = self.base_color + (alpha,)
            pygame.draw.ellipse(petal_surf, color_with_alpha, (0, 0, petal_width, petal_height))
            rotated_petal = pygame.transform.rotate(petal_surf, -angle_deg)
            rect = rotated_petal.get_rect(center=(int(px), int(py)))
            screen.blit(rotated_petal, rect.topleft)


# === MAIN CLASS ===
class MusicVisualizer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Live Music Visualizer")
        self.clock = pygame.time.Clock()
        self.stars = [Star() for _ in range(120)]
        self.sparkles = []
        self.flowers = []
        self.running = True

        # audio (microphone capture)
        self.p = pyaudio.PyAudio()
        self.stream = self.p.open(format=pyaudio.paInt16,
                                  channels=1,
                                  rate=SAMPLE_RATE,
                                  input=True,
                                  frames_per_buffer=CHUNK_SIZE)

        # add one persistent flower in the center
        self.flowers.append(Flower(WIDTH // 2, HEIGHT // 2, (200, 100, 255)))

    def get_audio_features(self):
        data = self.stream.read(CHUNK_SIZE, exception_on_overflow=False)
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
        volume = float(np.sqrt(np.mean(audio**2)))
        fft_features = np.abs(librosa.stft(audio, n_fft=FFT_BINS * 2)).mean(axis=1)
        return volume, fft_features

    def get_color_from_fft(self, fft_features):
        bass_idx, mids_idx = int(FFT_BINS * 0.1), int(FFT_BINS * 0.4)
        bass = np.mean(fft_features[:bass_idx])
        mids = np.mean(fft_features[bass_idx:mids_idx])
        treble = np.mean(fft_features[mids_idx:])
        r = clamp_int(bass * 2500, 0, 255)
        g = clamp_int(mids * 1500, 0, 255)
        b = clamp_int(treble * 1000, 0, 255)
        return (r, g, b), treble

    def run(self):
        print("Visualizer started...")
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

            self.screen.fill(BLACK)
            volume, fft_features = self.get_audio_features()
            color, treble_energy = self.get_color_from_fft(fft_features)

            # update center flower
            for f in self.flowers:
                f.base_color = color
                f.update(volume)
                f.draw(self.screen)

            # sparkles on treble
            if treble_energy > 0.05:
                for _ in range(2):
                    self.sparkles.append(Sparkle(random.randint(0, WIDTH),
                                                 random.randint(0, HEIGHT),
                                                 color))

            # update stars
            for s in self.stars:
                s.draw(self.screen, volume)

            # update sparkles
            self.sparkles = [sp for sp in self.sparkles if sp.lifespan > 0]
            for sp in self.sparkles:
                sp.update()
                sp.draw(self.screen)

            pygame.display.flip()
            self.clock.tick(60)

        # cleanup
        self.stream.stop_stream()
        self.stream.close()
        self.p.terminate()
        pygame.quit()


if __name__ == "__main__":
    MusicVisualizer().run()