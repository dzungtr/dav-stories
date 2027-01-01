"""Shot order, lengths and cues. Plain Python: shared by the renderer, the sound mix and the edit."""
FPS = 24

SHOTS = [  # name, frames
    ("sh010", 72),    # title and fiction notice
    ("sh020", 144),   # C-130J above the clouds
    ("sh030", 168),   # cargo bay, the ramp opens
    ("sh040", 192),   # red light, green light, jump
    ("sh050", 96),    # jumpers fall away from the aircraft
    ("sh060", 216),   # freefall over the burning city
    ("sh070", 96),    # altimeter
    ("sh080", 96),    # canopy opens
    ("sh090", 120),   # gliding to the airfield
]
TOTAL = sum(n for _, n in SHOTS)


def start(shot):
    """Start time of a shot in seconds."""
    t = 0
    for name, n in SHOTS:
        if name == shot:
            return t / FPS
        t += n
    raise KeyError(shot)


GREEN_FRAME = 84                       # sh040: the light turns green
CANOPY_FRAME = 36                      # sh080: the canopy fills
ALTIMETER = (1180, 900, 82)            # sh070: first value, last value, frame of the last value
EXPLOSIONS = [(420, 320, 26, 14), (-820, -240, 20, 46), (1500, -300, 34, 74)]  # sh090: x, y, size, frame

VOICE = [  # file stem in voice/, start time, subtitle, text for the scratch voice
    ("commander_1", start("sh030") + .5, "Nhớ lần cuối: mở dù ở độ cao 900 mét!",
     "Nhớ lần cuối. Mở dù ở độ cao chín trăm mét!"),
    ("commander_2", start("sh030") + 4.4, "Chuẩn bị nhảy dù!", "Chuẩn bị nhảy dù!"),
    ("commander_3", start("sh040") + GREEN_FRAME / FPS + .25, "Nhảy!", "Nhảy!"),
]
