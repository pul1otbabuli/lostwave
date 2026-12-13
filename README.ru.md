# lostwave

[English](README.md) · **[▶ Демо-страница](https://pul1otbabuli.github.io/lostwave/)** · **[🎛 Студия в браузере](https://pul1otbabuli.github.io/lostwave/studio/)** (слайдеры, seed, скачать WAV, без установки) · **[📦 Бесплатный CC0-пак на itch.io](https://pul1otbabuli.itch.io/lostwave-horror-pack-vol1)** (278 готовых WAV) · [30-секундное видео](docs/demo/lostwave-30s.mp4)

Процедурный звук для игр на Python (numpy + scipy). Библиотека делает одиночные SFX и цельную атмосферную музыку: стемы, бесшовные петли, воспроизводимость по `seed`. Выход: WAV 48 кГц, 16/24/32 бит. Делалась для хоррор-игры на UE5 и годится для любого движка.

```python
import lostwave as lw

x = lw.make("rope", seed=3, material="metal")       # одиночный звук
lw.write_wav("out/rope.wav", x)

song = lw.compose("music_box_lullaby", seed=7)       # музыка
mix, stems = song.render()                           # бесшовная петля + стемы
song.export("out/lullaby")                           # mix.wav, stems/*.wav, song.json
```

## Зачем

Звук, который ИИ-агент пишет кодом, почти всегда одинаковый: один `sin`/`square`, огибающая `exp(-t)`, иногда эхо. Получается узнаваемый «пищащий ксилофон», и музыка из таких звуков звучит как рингтон. В реальном звуке почти нет чистых тонов, всё в нём движется, слоится и звучит в пространстве. lostwave закрывает именно эти пробелы:

| Чего не хватает «звуку от ИИ» | Что делает lostwave |
|---|---|
| Шума и трения | шум в каждом слое, трение stick-slip (верёвка, трос), зернистые шаги, дыхание смычка и хора |
| Движения параметров | питч падает, фильтры свипаются, `env.drift` «дышит», вибрато вступает с задержкой |
| Слоёв | тело + текстура + атака + пространство в каждом пресете и инструменте |
| Физики материала | модальный синтез: гребёнка шкатулки (1 : 6.27 : 17.55), негармоничная струна фортепиано, пластина |
| Вариативности | `seed` → каждый вариант другой, но того же характера; у каждой ноты свой генератор |
| Пространства | реверб свёрткой (синтетическая или **ваша реальная IR**) |
| Музыкальной логики | мотив → развитие → фразы A A′ B каденция, голосоведение, марковские прогрессии в мрачном ладу |
| Технической чистоты | без DC, без щелчков на краях, петли без шва и без провала громкости, пик ≤ −1 dBFS |

## Установка

```bash
pip install lostwave
pip install git+https://github.com/pul1otbabuli/lostwave   # свежий код из GitHub вместо релиза
```

Для разработки:

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/macOS: source .venv/bin/activate)
pip install -e .                                     # numpy, scipy
pip install -e ".[dev]"                              # + pytest, ruff, matplotlib (тесты и превью)
```

Нужен Python 3.10+. Синтез идёт на **48 000 Гц, частота зафиксирована** (`lw.SR`). Другую частоту файла даёт `write_wav(..., sr=44100)`: сигнал ресемплируется, высота и длительность сохраняются.

## Быстрый старт: SFX

```bash
python -m lostwave list                               # пресеты и параметры
python -m lostwave render rope -o out/rope.wav --seed 3 --set material=metal
python -m lostwave variants footstep -o out/steps -n 8 --set surface=wood
python -m lostwave render drone -o out/drone.wav --set loop=false --set dur=20
python -m lostwave all -o out -n 3                    # демо-набор всего
python -m lostwave check                              # самопроверка: NaN / клиппинг / тишина
```

```python
import lostwave as lw
x = lw.make("heartbeat", seed=5, bpm=70, muffled=0.7)
lw.write_wav("out/heart.wav", x, bits=24)
lw.render_variants("footstep", "out/steps", n=8, surface="gravel")
```

Один и тот же целый `seed` даёт побитово тот же звук. `seed=None` даёт новый случайный вариант при каждом вызове.

### Пресеты (26)

| Пресет | Что это | Параметры (по умолчанию) | Каналы |
|---|---|---|---|
| `ambience` | Фон помещения: вентиляция, низкий гул, редкие капли, далёкие глухие удары. **Петля** | `dur=20.0`, `drips=True`, `rumble=True`, `loop=True` | стерео |
| `bell` | Далёкий колокол/гонг; `dull` 0..1 делает его глуше | `f0=196.0`, `dur=7.0`, `dull=0.3` | стерео |
| `breath` | Дыхание; `panic` учащает, `close` приближает «к уху» | `dur=5.0`, `per_min=14.0`, `panic=0.0`, `close=0.6` | стерео |
| `rope` | Трение верёвки о деревянный блок (`wood`) или стального троса о металлический блок (`metal`); для дверного скрипа не годится | `dur=1.6`, `pitch=300.0`, `rough=0.6`, `material='wood'`, `room=0.25` | стерео (`room=0`: моно) |
| `drip` | Одна капля | `room=0.5` | стерео (`room=0`: моно) |
| `drone` | Тёмный гудящий дрон; `dark` глухость, `tension` диссонанс. **Петля** | `dur=12.0`, `root=41.2`, `dark=0.6`, `tension=0.35`, `loop=True` | стерео |
| `fluorescent` | Гул и мерцание лампы; `mains` 50/60 Гц | `dur=6.0`, `mains=50.0`, `flicker=0.6` | моно |
| `footstep` | Один шаг; `surface`: concrete \| wood \| metal \| gravel | `surface='concrete'`, `weight=1.0`, `room=0.0` | моно |
| `heartbeat` | Сердцебиение «лаб-даб» с неровным ритмом | `dur=8.0`, `bpm=62.0`, `intensity=0.7`, `muffled=0.5` | моно |
| `impact` | Удар/хлопок/падение; `size` 1 = дверь, 2+ = обвал | `size=1.0`, `dur=3.0`, `metal=0.0`, `room=0.35` | стерео (`room=0`: моно) |
| `scrape` | Скрежет металла по металлу/камню | `dur=2.5`, `pitch=420.0`, `pressure=0.6` | стерео |
| `static` | Помехи радио/ТВ | `dur=4.0`, `crackle=0.5`, `whine=0.3`, `lofi=True` | моно |
| `stinger` | Jump scare: обратная реверберация → пауза → удар → скрежет смычка по металлу | `dur=4.0`, `pitch=520.0`, `pre=0.9` | стерео |
| `whisper` | Шёпот-бормотание без слов (формантный шум) | `dur=4.0`, `intensity=0.8`, `voices=2` | стерео |
| `crt_whine` | Свист строчной развёртки кинескопа (15625/15734 Гц) и гул трансформатора | `dur=5.0`, `standard='pal'`, `hum=0.5` | моно |
| `distant_siren` | Сирена воздушной тревоги вдали; `kind`: wail \| yelp | `dur=14.0`, `kind='wail'`, `distance=0.7` | стерео |
| `geiger` | Счётчик Гейгера, щелчки по Пуассону; `intensity` 0..1 | `dur=6.0`, `intensity=0.4` | моно |
| `numbers_station` | «Номерная станция»: позывной + синтетический голос без слов в АМ-эфире | `dur=10.0`, `voice=0.7`, `static=0.5` | моно |
| `radio_tuning` | Кручение ручки настройки: эфир, свисты, обрывки станций | `dur=8.0`, `stations=3` | моно |
| `relay` | Реле / коммутатор: удар якоря и дребезг контактов; `clicks` - серия | `clicks=1`, `interval=0.35`, `size=1.0` | моно |
| `typewriter` | Печатная машинка: литеры, пробел, звонок и перевод каретки | `dur=4.0`, `wpm=50.0`, `room=0.2` | стерео |
| `vhs` | Плёнка VHS: тёмный аккорд на растянутой плёнке, головки, шипение, выпадения | `dur=6.0`, `wobble=0.7`, `noise=0.5` | стерео |
| `vinyl_crackle` | Пластинка без музыки: треск, шорох, щелчок царапины каждый оборот | `dur=8.0`, `wear=0.5`, `rpm=33.33` | стерео |
| `speech` | Речь на выдуманном языке: язык узнаваем, слов не разобрать; `voice`, `mood`, `lang` | `dur=6.0`, `voice='male'`, `mood='calm'`, `lang=0`, `muffle=0.0`, `room=0.15` | стерео (`room=0`: моно) |
| `murmur` | Бормотание себе под нос; `voices` > 1 - толпа, молитва за стеной | `dur=8.0`, `voices=1`, `lang=0`, `muffle=0.45`, `room=0.35` | стерео |
| `humming` | Напевание колыбельной: `hum` - с закрытым ртом, `folk` - на слоги | `dur=10.0`, `voice='female'`, `key='E'`, `style='hum'`, `room=0.45` | стерео |

Петли `drone` и `ambience` длятся от `dur` до `dur + 0.05` с: точка шва подбирается по фазе низких тонов, поэтому громкость в шве не проседает.

![Спектрограммы пресетов](docs/presets.png)

## Быстрый старт: музыка

```bash
python -m lostwave styles
python -m lostwave song dark_ambient -o out/ambient --seed 3 --bars 16 --key A --scale phrygian --stems
python -m lostwave song piano_lament -o out/lament --seed 1 --bpm 66 --no-loop   # с естественным хвостом
python -m lostwave song music_box_lullaby -o out/box --stems --set decay=1.0 --set wrong=0.1
python -m lostwave song tension_chase -o out/chase --stems --midi --lufs    # + song.mid, громкость -18 LUFS
```

```python
import lostwave as lw
song = lw.compose("dark_ambient", seed=3, bars=16)   # bpm/key/scale можно переопределить
mix, stems = song.render()                           # (n, 2) и {имя: (n, 2)}; sum(stems) == mix
info = song.export("out/ambient", stems=True)        # dict = содержимое song.json
song.export("out/ambient", midi=True, lufs=-18)      # + song.mid (дорожка на стем), громкость по BS.1770
```

**Громкость.** По умолчанию файлы нормализуются по пику. `lw.make(..., lufs=-16)`, `song.render(lufs=-18)` и
`--lufs` в CLI приводят к громкости по ITU-R BS.1770 с лимитером true peak −1 dBTP; у песни одна огибающая
усиления идёт на микс и на все стемы, сумма стемов по-прежнему равна миксу. Редкие щелчки лимитер не давит ради
цели, поэтому они остаются тише: при −16 `geiger` ≈ −25, `relay` ≈ −23, `vinyl_crackle` ≈ −20 LUFS.

**MIDI.** `song.mid`: темп, размер, тональность и по дорожке на каждый стем (то же имя), ударные на 10-м канале.
Тембры синтеза, humanize и микроотстройка не переносятся.

### Стили (6)

| Стиль | Размер, темп, лад по умолчанию | Что звучит | Свои параметры |
|---|---|---|---|
| `dark_ambient` | 4/4, 56 bpm, 16 тактов, C# phrygian | пэды с голосоведением (sus2/add9/cluster), суб, хоровые вздохи, редкие ноты фетрового пианино, далёкий металл | — |
| `music_box_lullaby` | **3/4**, 84 bpm, 16 тактов, E harmonic minor | шкатулка: мелодия A A′ B cad + «бас-аккорд-аккорд», тихие струнные; шкатулка расстраивается к концу | `decay=1.0` (расстройка), `wrong=0.05` (доля «неправильных» нот) |
| `industrial_pulse` | 4/4, 104 bpm, 8 тактов, E phrygian | эвклидовы бочка/металл/хэты, бэкбит, пульсирующий бас, перегруженные стабы, райзер | — |
| `tension_chase` | 4/4, 140 bpm, 8 тактов, D harmonic minor | остинато шестнадцатыми, томы по эвклиду, бас восьмыми, струнные с мотивом, кластерные удары, райзер | — |
| `piano_lament` | 4/4, 60 bpm, 16 тактов, F minor | фортепиано с фетром (мелодия + разложенные аккорды), струнные и виолончель во второй половине | — |
| `ballad` | 4/4, 72 bpm, 40 тактов, A minor | песня: вступление, куплет, припев, куплет, припев, кода; голос поёт мелодию, припев повторяется теми же словами, в припеве струнные и мягкий пульс | голос всегда (по умолчанию `female`) |

Голос можно добавить в любой стиль: `lw.compose("music_box_lullaby", seed=3, vocal="child")` или
`lostwave song piano_lament --vocal male --vocal-style classical` (`folk`, `classical`, `hum`, `chant`); `lang` - номер
выдуманного языка слов (по умолчанию = seed).

### Голос

Формантный синтез (импульсы голосовой щели через пять движущихся резонансов тракта, как у классических
синтезаторов речи) плюс выдуманный язык: у каждого номера `lang` свой набор звуков, форма слогов и словарь, где
несколько коротких слов повторяются часто. Интонация идёт от знаков препинания. Получается язык, который «вот-вот
поймёшь», но понимать нечего: слов нет.

```bash
lostwave say "mira ka teli? na-u mo, keni sa." --voice child -o child.wav       # свои слоги
lostwave say --lang 7 --dur 8 --voice old --mood mumble --muffle 0.6 -o wall.wav # сгенерированная речь за стеной
lostwave render murmur --set voices=6 -o crowd.wav                              # бормочущая толпа
lostwave song ballad --seed 4 --stems -o out/ballad                             # целая песня с голосом
```

```python
x = lw.voice.speak("ta-li no maru, keni sa? lo-ma te!", voice="female", mood="scared")
x = lw.voice.sing([(0.0, 0.5, "A4"), (0.5, 0.5, "C5"), (1.0, 1.5, "E5")], voice="female", lyrics="la li mo")
```

Голоса: `male`, `female`, `child`, `old`, `creature`. Манеры: `calm`, `angry`, `scared`, `sad`, `pray`, `mumble`.
Текст латиницей: `-` делит слоги, `,` пауза, `.` вниз, `?` вверх, `!` восклицание, заглавная гласная - ударение;
`whisper=True`, `muffle` (за стеной), `room`.

Честно: это синтезатор, а не записанный актёр. Вблизи звучит как хороший старый синтезатор речи с живой
интонацией; убедительнее всего - приглушённо, издалека, по радио, толпой или в пении с реверберацией. Настоящих слов
не говорит.

У всех стилей работают `seed`, `bars`, `bpm`, `key` и `scale` (`minor`, `phrygian`, `locrian`, `harmonic_minor`, `dorian`, `major`, `whole_tone`, `chromatic`).

![industrial_pulse: спектрограмма и онсеты на сетке долей](docs/style_industrial_pulse.png)

Превью остальных стилей лежат в [docs/](docs/): `style_*.png`, сверху спектрограмма, снизу огибающая онсетов на сетке долей. Пересобрать их можно командой `python tools/make_docs.py`.

### Песня вручную

```python
from lostwave.music import Song, euclid, voice_lead

song = Song(bpm=72, bars=4, beats_per_bar=4, seed=7, key="D", scale="phrygian")
pad = song.track("pad", "pad", gain_db=-4, reverb_send=0.5)
box = song.track("box", "music_box", pan=0.2, humanize=0.3)
for bar, deg in enumerate([0, 1, 5, 0]):
    for p in song.scale.chord(deg, "sus2", 3):
        pad.add(bar * 4, 4, p, vel=0.6)                    # t и dur - в долях
    for i, hit in enumerate(euclid(5, 8, bar)):
        if hit:
            box.add(bar * 4 + i / 2, 0.5, song.scale.note(deg + 4, 5))
song.export("out/by_hand")
```

Полный пример: [examples/song_by_hand.py](examples/song_by_hand.py).

## Архитектура

```
lostwave/
  core.py      SR=48000, типы, mix, Canvas (раскладка во времени), fade, normalize, loopable, periodic
  osc.py       sine saw square (PolyBLEP) tri noise(white/pink/brown) fm additive modal impulses
  env.py       decay perc adsr points drift lfo window_bursts
  fx.py        filt (7 типов биквада, свипы), dc_block, sat, bitcrush, ringmod, tremolo, limit, speed,
               delay, make_ir, reverb (синтетическая или своя IR), autopan
  io.py        write_wav (16/24/32 бит, ресемплинг), read_wav
  presets.py   14 SFX-пресетов, REGISTRY
  sample.py    реальные записи: load, underlay, granular/variants, load_ir, convolve
  music/
    theory.py      midi()/hz(), SCALES, Scale.note/chord/contains, progression (Марков), voice_lead, euclid
    instruments.py pad strings choir music_box felt_piano pluck bass sub stab + ударные:
                   kick snare hat_closed hat_open tom_low tom_mid clang rim industrial_hit riser
    sequencer.py   Note, Track, Song: render() -> (mix, stems), export() -> mix.wav + stems/ + song.json
    compose.py     мотив и развитие, melody(), chord_voicings(), 5 стилей, compose()
```

Ключевые решения:

* **Инструменты собраны только из кирпичиков** `osc`/`env`/`fx`. Сигнатура у всех одна: `inst(pitch, dur, vel, rng, **kw) -> массив с хвостом релиза`. `pitch` задаётся в Гц, у ударных это имя. Каждый инструмент начинается и заканчивается нулём.
* **Сумма стемов равна миксу** (погрешность ~1e-16). Реверб общий, это свёртка с одной IR: стем = dry + send·(dry ⊛ IR), и по линейности сумма сохраняется. Мастер только линейный: один коэффициент на микс и все стемы. Лимитера на мастере нет намеренно, любая нелинейность сломала бы равенство. Пики держит общий коэффициент, и он гарантирует пик ≤ −1 dBFS и у микса, и у каждого стема.
* **Петля** длится ровно `loop_samples = round(bars · beats_per_bar · 60/bpm · 48000)` сэмплов. Хвосты нот и реверба не обрезаются, а заворачиваются на начало (циклическая свёртка). IIR-фильтры треков считаются в установившемся режиме (`core.periodic`), поэтому шов не отличается от любого другого места.
* **У каждой ноты свой генератор**: `SeedSequence(seed, трек, нота)`. Правка одного трека не меняет звучание остальных.
* **Свип-фильтры устойчивы.** Коэффициенты считаются векторно, блоки дробятся на быстрых участках, мгновенные скачки частоты сглаживаются до ~250 окт/с. Без этого биквад на скачке давал выброс ×20.

## Кирпичики для своих звуков

```
lostwave.osc   sine saw square tri noise(white/pink/brown) fm additive modal impulses
lostwave.env   decay perc adsr points drift lfo window_bursts
lostwave.fx    filt(lowpass/highpass/bandpass/notch/peak/lowshelf/highshelf; число ИЛИ кривая = свип)
               dc_block sat bitcrush ringmod tremolo delay reverb(ir=...) autopan speed limit
lostwave.core  Canvas mix pan normalize fade loopable periodic trim_tail
```

Пример сборки своего звука: [examples/custom_sound.py](examples/custom_sound.py).

## Рецепт звука (держите в голове)

1. **Тело**: низкий тон с падением питча или модальный синтез (`osc.modal`) для дерева, металла, колоколов.
2. **Текстура**: шум через `filt` или поезд импульсов через резонаторы (трение).
3. **Атака**: 2–10 мс высокочастотного шума-щелчка.
4. **Движение**: умножьте частоту или срез на `2 ** (env.drift(...) * глубина)`.
5. **Грязь и пространство**: `fx.sat`, затем `fx.dc_block` (если `asym > 0`), затем `fx.reverb`.
6. **Финал**: `lw.fade` и `lw.normalize`. Модальный слой, обрезанный раньше затухания, тоже проведите через `fade`.

## Реальные записи (`lostwave.sample`)

Синтез хорош для движения и вариативности, запись лучше передаёт материал. Библиотека ничего не скачивает: пути к своим (например, CC0) файлам вы даёте сами.

```python
rec = lw.sample.load("my_door.wav")                          # любая частота -> 48 кГц
x = lw.sample.underlay(lw.make("rope", seed=3, room=0), rec, gain_db=-9, highpass=120)
grains = lw.sample.variants(rec, n=8, dur=1.5, grain=0.06, pitch_spread=3)   # 8 пересборок
wet = lw.sample.convolve(x, lw.sample.load_ir("church_ir.wav"), mix=0.3)     # реальная IR
song = lw.compose("dark_ambient", seed=1); song.ir = lw.sample.load_ir("cave_ir.wav")   # и в музыке
```

Пример: `python examples/with_sample.py запись.wav [IR.wav]`.

## Набор для движка: `lostwave pack`

```bash
lostwave pack --engine ue5 --out LostwavePack                     # все SFX x 4 варианта + 5 песен со стемами
lostwave pack --engine godot --out pack --presets footstep,rope --styles dark_ambient --variants 8
lostwave pack --engine unity --out pack --lufs                    # громкость: SFX -16, музыка -18 LUFS
```

Раскладывает WAV по папкам в стиле движка (UE5: `Audio/SFX/<Name>/A_<Name>_01.wav`, `Audio/Music/<Style>/Stems/...`;
Godot: `audio/...`; Unity: `Assets/Audio/...`), рядом с каждой песней кладёт `song.json` и `song.mid`, в корень `manifest.json`.
Руководства: [UE5](docs/ue5.md), [Godot](docs/godot.md), [Unity](docs/unity.md). Скрипты для Godot и Unity
([integrations/](integrations/)) в движках **пока не проверялись**.

## Адаптивная музыка и UE5

* **Стемы как вертикальные слои.** `song.export(..., stems=True)` пишет `stems/<трек>.wav` той же длины, что и `mix.wav`. Все стемы начинаются в одну и ту же сэмпл-точку и складываются ровно в микс. Запустите их одновременно и управляйте громкостью слоёв (напряжение = добавить `toms`/`hits`). Реверб уже вшит в каждый стем как send, поэтому слой, выведенный в ноль, уносит и свой хвост.
* **Петли.** В импорте включите Looping. Петля бесшовна: хвосты прошлого прохода уже лежат в начале файла. Учтите, что при самом первом запуске начало звучит так, будто петля уже играла.
* **Quartz.** В `song.json` есть `bpm`, `beats_per_bar`, `bars`, `loop_samples`, `sample_rate`, `key`, `scale`. Заведите Quartz Clock с этим bpm и размером и квантуйте переходы по тактам. Длина петли ровно `loop_samples`, `bpm` можно переопределять: `--bpm 90`.
* **SFX.** Шаги, удары и трение рендерьте через `variants -n 6..10` и кладите в Sound Cue: **Random** (без повторов подряд) + **Modulator** (pitch ±5%, volume ±10%). Одиночные SFX для 3D рендерьте сухими (`room=0`, моно), реверб добавит движок. Стерео нужно для 2D-фонов.
* Для рантайм-вариативности лучше заранее нарендерить 8–20 вариантов, чем генерировать звук на лету.

## Проверка

```bash
pytest          # ~460 тестов, ~2 мин
ruff check .
python -m lostwave check
```

Что проверяется. Каждый пресет и стиль: конечные значения, пик ≤ 0 dBFS, RMS > −50 дБ, нет DC, края без щелчков, шов петли не больше типичного скачка между сэмплами, `seed` воспроизводим побитово, варианты различимы. Музыка: все ноты в выбранной гамме, кроме помеченных `Note.wrong` (и они действительно вне гаммы); голоса в заявленном диапазоне трека; длина равна `loop_samples`; сумма стемов равна миксу (1e-6); CLI отрабатывает на всех стилях; `write_wav` во всех форматах читается обратно; свип-фильтры не раскачиваются.

## Сильные стороны

* **Атмосфера:** дроны, фоны помещений и пэды, которые медленно движутся и не повторяются; петли без слышимого шва.
* **Текстуры и материалы:** трение (верёвка, трос, скрежет), удары по дереву и металлу, шаги по разным
  поверхностям — всё из физических моделей, каждый seed даёт новый дубль того же характера.
* **Адаптивная музыка:** стемы, которые ровно складываются в микс, и петли точно известной длины для вертикальных
  слоёв и переходов по тактам в UE5, Godot и Unity.
* **Конвейер:** всё зависит только от seed и параметров, весь набор звуков перерендеривается за минуту.

## Честная оценка (по прослушиванию)

Тесты доказывают техническую чистоту, хорошо ли звучит — решают уши. Итоги прослушивания мейнтейнером:

* **Работает:** `footstep`, `drone` (петля) и `rope`. `rope` задумывался как скрип двери, но как дверь он не убеждает;
  зато это убедительная верёвка по деревянному блоку (`wood`) и стальной трос по металлическому блоку (`metal`).
* **Переделано после первого прослушивания** (ждёт отзывов): `impact` (импульс удара + моды конструкции вместо синуса
  с падением высоты), `stinger` (обратная реверберация + смычок по металлу), `music_box_lullaby` (новая мелодия
  по фразам в натуральном миноре).
* **При первом прослушивании оценено как слабое, ещё не переделано:** остальные стили музыки (`dark_ambient`,
  `industrial_pulse`, `tension_chase`, `piano_lament`) и остальные SFX.
* **Голос** (`speech`, `murmur`, `humming`, `ballad`, вокал в других стилях): одобрен на слух после трёх
  раундов правок. Шум согласных был слишком ярким и нарастал слишком быстро, поэтому каждое «с» слышалось как «тс»;
  спетые фразы обрывались, а не затухали.
* **Новое, человек ещё не слушал:** аналоговые пресеты.
* **Общие пресеты (0.4.0), после двух-трёх раундов прослушивания:**
  * одобрены: `notify`, `ui_click` (после переделки: первые тапы звучали как типичный «ИИ-звук», старые остались
    как `material="synthetic"`), `gunshot` (после переделки: волна давления и перегруз), `explosion` (после
    переделки, старый лёгкий вариант стал `kind="firecracker"`), `powerup` `magic` (старый мультяшный стал
    `style="sparkle"`), `jingle` (`gameover` переписан, старый стал `kind="doom"`), все `rain`, ручей и прибой
    `water`, `wind` с завываниями и `fire` bonfire;
  * после последней правки ещё не слушали: костёр и свеча `fire` (собраны заново вокруг треска) и опцию `shockwave`
    у `explosion`;
  * ещё не оценены: `jump`, `coin`, `hit`, `laser`, `whoosh`.
* **0.5.0: вторые версии после первого публичного отзыва** (читатель Хабра прошёлся по всем пресетам). Старые
  версии остались опциями (`style="classic"` и подобные):
  * одобрены: `footstep` по металлу и гравию на модели тела, `gunshot` (громкий «бах» в середине, по умолчанию сухой;
    эхо на улице - `echo=`), `rope`, новая монетка `coin` retro (треугольник звукочипа; старые - `style="pulse"` и
    `"arpeggio"`), `numbers_station`;
  * сойдёт, будем улучшать: скрип половицы после шага по дереву (`footstep(creak=)`);
  * после последней правки ещё не слушали: `footstep` по дереву, меч `hit`, `typewriter`, `breath`;
  * ещё не оценены: `hit` punch и retro, `scrape`, `relay`, `vinyl_crackle`, капли и пузыри `water`, `vhs`, свист `wind`;
  * **русская речь** (`lw.voice.speak("Не открыв+ай дверь.")`) - эксперимент: слова в основном различимы, но голос
    глухой и искусственный, а `clear=` пока не вытягивает согласные. Мягкий голос по умолчанию хорош для
    неразборчивой речи и шёпота.
* **Конструктор** (`lw.design`): первый `hit` звучал искусственно, его пересобрали на модели `impact`; стекло и
  керамика звенели как колокол и тоже переделаны. После этого материалы оценены «куда лучше». `tone`, `noise` и
  `crackle` — сырые кирпичики и сами по себе звучат синтетически.

## Ограничения

* Синтез не заменяет записи настоящих слов и актёров, живого оркестра вблизи, гитары и сольного акустического рояля. Голос говорит и поёт на выдуманных языках и (экспериментально) по-русски, вблизи звучит синтетически. Для них используйте записи (свои можно подмешать через `lostwave.sample`). Цель библиотеки — атмосферная и жанровая музыка и SFX как фон и адаптивные слои.
* Частота синтеза фиксирована: 48 кГц.
* Рендер офлайн и не реального времени на Python. Песня из 16 тактов рендерится за 2.5–6.5 с на процессоре от 4 ядер (3–10 с на одном ядре); звук в рантайме генерировать не стоит.
* MIDI-экспорт переносит ноты, темп, размер и тональность, но не тембры, humanize и микроотстройку.
* Синтетическая IR — это приближение. Для настоящего помещения подключите реальную IR через `sample.load_ir`.
* Слишком быстрые свипы фильтра (> ~250 октав/с) сглаживаются ради устойчивости.

## Как сделано

* **Без нейросетей и без сэмплов.** Каждый звук вычисляется из осцилляторов, шума, фильтров, резонаторов и огибающих
  на numpy/scipy. В репозитории нет записей, в результате нет чужого звука. (Если вы подмешиваете свои записи через
  `lostwave.sample`, у этих частей остаётся их собственная лицензия.)
* **Код написан с помощью LLM** (Claude) и проверяется автоматическими тестами, которые измеряют, а не верят на слово.
* **Слушает человек.** Тесты доказывают техническую чистоту; хорошо ли это звучит, решают уши.

## ИИ-агенты

* **MCP-сервер:** `claude mcp add lostwave -- lostwave mcp --out RawAudio` (или JSON-конфиг для Claude Desktop и
  Cursor) даёт агенту инструменты `list_presets`, `render_sfx`, `compose_song`, `pack`. Файлы пишутся только внутри
  указанной папки. Подробно: [docs/mcp.md](docs/mcp.md). В Claude Desktop и Cursor **пока не проверялся**.
* **Навык для Claude:** скопируйте [integrations/claude-skill](integrations/claude-skill/) в `~/.claude/skills/lostwave/`.
* [`llms.txt`](llms.txt) — краткий справочник API для LLM; [`AGENTS.md`](AGENTS.md) — правила для агентов,
  которые пишут код в этот репозиторий.

Агенты не слышат: всё, что они отрендерили, — кандидаты для вашего прослушивания.

## Подсказка для ИИ-агента (вставьте в CLAUDE.md проекта)

> Звуки и музыку генерируем только через `lostwave` (`import lostwave as lw`). Сначала смотри `python -m lostwave list` и `python -m lostwave styles`.
> Новый звук собирай слоями: тело + текстура (шум) + атака + пространство. Параметры двигай через `env.drift`/`env.points`. Не используй голые `np.sin` с `exp(-t)`.
> Всегда задавай целый seed, затем `lw.fade`, `lw.normalize`, `lw.write_wav`. Музыку собирай через `lw.compose(...)` или `lostwave.music.Song`, инструменты бери из `lostwave.music.INSTRUMENTS`.
> После изменений запускай `pytest` и `python -m lostwave check`.

## Лицензия

* Код: **MIT**, см. [LICENSE](LICENSE).
* **Звук, сгенерированный lostwave, распространяется по CC0 1.0** (общественное достояние): можно использовать
  в коммерческих играх без указания авторства (упоминание приветствуется). Это касается и демо-звука и видео
  в репозитории.
