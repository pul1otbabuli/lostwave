# Changelog

Формат: [Keep a Changelog](https://keepachangelog.com/ru/1.1.0/), версии по [SemVer](https://semver.org/lang/ru/).

## [Unreleased]

### Добавлено
- `numbers_station(pitch=1.0)`: высота позывного и свиста гетеродина (0.25..3). По умолчанию звук прежний.
- Студия: длительность музыки показана в секундах («8 bars · 34 s»), выбор от 2 до 32 тактов.

### Изменено
- **Вторые версии звуков по первому отзыву с Хабра.** Старые версии не удалены: каждая доступна через параметр
  и звучит бит в бит как раньше.
  - `footstep` дерево, металл, гравий: на модели тела, как `impact` (пятка и носок возбуждают моды пола, гравий -
    сотни мелких щелчков камешков; у дерева и металла нет шороха подошвы, на слух он был «шшш» после шага).
    Бетон не изменился. Старые: `style="classic"`.
  - `gunshot`: волна давления Фридлендера, хлопок газов, толчок давления, перегруз микрофона, эхо на улице
    из отражений самого выстрела (шумовой хвост звучал ветром) и ранние отражения в комнате. Старый: `style="classic"`.
  - `hit` punch (свист руки, глухой удар по телу, шлепок), sword (плотные металлические моды, скрежет, долгий
    хвост), retro (шумовой
    канал звукочипа). blunt не изменился. Старые: `style="classic"`.
  - `coin` retro: две ноты (прыжок на кварту или квинту), громкость гаснет ступеньками по кадрам. Старое
    арпеджио: `style="arpeggio"`.
  - `typewriter`: клавиша, удар литеры (у каждой литеры свой звон, глухой удар по валику) и спуск каретки -
    отдельные события, строки с переводом каретки.
    Старый: `style="classic"`.
  - `breath`: ровный шум воздуха через неподвижные форманты речевого тракта. Старый: `style="classic"`.
  - `scrape`: трение возбуждает моды тащимого предмета и поверхности; новый параметр `surface` (metal | stone).
    Старый: `style="classic"`.
  - `relay`: маленький яркий стальной щелчок и глухой стук корпуса. Старый: `style="classic"`.
  - `vinyl_crackle`: густой мелкий треск, разный в каналах, редкие щелчки пыли. Старый: `style="classic"`.
  - `water` drip: капля как у пресета `drip`; bubbles: пузыри воздуха всплывают пачками. Прежний bubbles теперь
    `kind="boil"`.
  - `rope`: новый `style="sway"` - отдельные скрипы под качающимся грузом. По умолчанию прежний `pull`.
- Конструктор: пример `static_layered` (два `static` с разными настройками - идея слушателя). Пример
  `steps_on_metal_crate` закреплён на прежнем шаге по металлу (`style="classic"`), чтобы звучал как раньше.
- `vhs`: регуляторы стали слышны. `wobble` плавает до ±1.8 % скорости (было ±0.6 %, на слух почти ничего), `noise`
  даёт шипение, тиканье головок и выпадения заметно громче. Звук по умолчанию изменился.
- `wind`: `whistle` растёт быстрее линейного (при 1 свист в 11 раз громче прежнего). При 0.3 (по умолчанию) звук
  бит в бит прежний.
- Студия: длительность по умолчанию у долгих звуков 5-8 с вместо 10-20 (в браузере они считались долго).

### Исправлено
- `numbers_station` падал при `dur` короче позывного (около 4.5 с).

## [0.4.0] - 2026-12-09

### Добавлено
- **Конструктор звука `lw.design(spec)`**: любой звук из слоёв, описанных данными (JSON). Слои: `noise`, `tone` (кривая высоты, унисон, вибрато, FM, гармоники), `hit` (удар по телу из материала на модели пресета impact: wood/metal/glass/plastic/stone/skin/ceramic, подскоки, дребезг), `crackle`, `preset` (любой пресет как слой). У каждого слоя огибающая, фильтры с кривыми, перегруз, bitcrush, панорама, реверс; на весь звук - фильтры, эхо, реверб, бесшовная петля. Ошибки говорят, где именно (`layers[2].filter.kind: ...`). Правка одного слоя не меняет остальные. CLI `lostwave design` (`--example`, `--print`, `--help-spec`), MCP-инструмент `design_sfx`, справка и примеры в [docs/design.md](docs/design.md).
- **Звуки не только для хоррора: 15 общих пресетов** для игр любого жанра, приложений и видео.
  - Интерфейс: `ui_click` (tap/tick/toggle_on/toggle_off/key), `notify` (message/success/error/warning/reminder; glass/marimba/soft/retro), `whoosh`.
  - Игровые действия: `jump`, `coin`, `powerup`, `hit` (punch/sword/blunt/retro), `explosion` (волна давления, перегруженный бас, гул на секунды, обломки; `distance`, `drive`, `shockwave`; лёгкий `kind="firecracker"`), `laser` (retro/blaster/zap), `gunshot` (pistol/rifle/shotgun, `distance`, `indoor`), `jingle` (win/levelup/lose/gameover/start/secret × retro/bright/dark).
  - Природные стерео-петли: `rain` (street/leaves/roof/window/water, `intensity`, `thunder`), `wind` (`strength`, `whistle`), `fire` (candle/campfire/bonfire), `water` (stream/waves/drip).
  - Модули `lostwave/presets_game.py` и `lostwave/presets_nature.py`; все пресеты есть в студии и в сборщике пака.
  - Тонкая настройка: `ui_click(material=plastic|wood|glass|metal|soft|pop|synthetic, brightness, size)`, `gunshot(caliber, drive)`, `explosion(kind=blast|firecracker, drive, shockwave)`, `powerup(style=magic|sparkle, pitch, dark)`, `fire(roar, crackle)`, `wind(howl)`, `water(kind=bubbles, period)`.

### Исправлено
- `make(..., lufs=...)` для петель `rain`, `wind`, `fire`, `water` меряет громкость как у петли (раньше - только `drone` и `ambience`); список - `lw.LOOP_PRESETS`.

## [0.3.0] - 2026-12-08

### Добавлено
- **Студия в браузере** ([docs/studio/](docs/studio/), на сайте `/studio/`): выбрать пресет или стиль музыки, двигать слайдеры, менять seed, «Mutate», слушать и скачать WAV (16/24 бит, по желанию -16/-18 LUFS); ссылка хранит настройки. Python работает прямо на странице через Pyodide (numpy и scipy с его CDN, ~20 МБ при первом заходе, дальше из кэша), звук считает тот же код lostwave: результат совпадает с `pip install lostwave` до ~1e-13 (ниже точности 24-битного WAV). Сборка данных: `tools/build_studio.py` (вызывается и из `tools/build_demo.py`).
- **`lw.Sound`** - результат `make()` и `Song.render()`: подкласс `numpy.ndarray` (весь старый код работает как раньше) с `.save()`, `.play()` (нужен `pip install "lostwave[play]"`), `.samples`, `.sr`, `.duration`, `.channels`, плеером в Jupyter (`_repr_html_`), сложением звуков разной длины (`a + b`) и `* gain`.
- **9 пресетов «аналогового хоррора»**: `vhs`, `crt_whine` (строчная частота PAL 15625 Гц / NTSC 15734 Гц), `vinyl_crackle`, `numbers_station`, `geiger`, `relay`, `typewriter`, `distant_siren` (wail/yelp), `radio_tuning`.
- **`fx.tape(x, wow, flutter, hiss, dropouts, age, seed)`** - износ плёнки: плавание скорости, шипение, выпадения, завал верхов; длина сохраняется.
- **`lw.loudness`** - громкость по ITU-R BS.1770-4 на numpy/scipy: `lufs()`, `true_peak_db()` (4x передискретизация), лимитер true peak `limiter_gain()`, `normalize(x, target)`. Цели: `SFX_LUFS = -16`, `MUSIC_LUFS = -18`, потолок -1 dBTP.
  - `make(name, lufs=-16)`, `render_variants(..., lufs=...)`, `Song.render(lufs=-18)` / `Song.export(lufs=...)`; для песни одна огибающая усиления применяется к миксу и всем стемам (сумма стемов по-прежнему равна миксу, длина петли не меняется, огибающая петли циклическая).
  - CLI: `--lufs [LUFS]` у `render`/`variants`/`all` (без числа -16) и `song` (без числа -18); `pack --lufs`.
  - Щелчки и короткие транзиенты лимитер не сплющивает ради цели: большинство пресетов попадает в -16 точно, но редкие щелчки остаются тише (при -16: footstep ~-17, vinyl_crackle ~-20, relay ~-23, geiger ~-25 LUFS).
- **Экспорт MIDI** (`lostwave.music.smf`, свой писатель SMF тип 1, без зависимостей): `song.to_midi()`, `lw.music.write_midi(song, path)`, `song.export(..., midi=True)`, CLI `song --midi`; `pack` кладёт `song.mid` рядом с `song.json`. Дорожка на каждый стем с тем же именем, темп/размер/тональность, ударные на 10-м канале (GM), GM-программы по смыслу инструмента. Не переносятся humanize и микроотстройка (округление до полутона).

- **MCP-сервер** `lostwave mcp --out DIR` (`lostwave.mcp`, stdio, без зависимостей): инструменты `list_presets`, `render_sfx`, `compose_song`, `pack`; файлы пишутся только внутри DIR. Проверен тестами и официальным клиентом MCP Python SDK; в Claude Desktop и Cursor пока не проверялся. Документация: `docs/mcp.md`.
- **Для ИИ-агентов:** `AGENTS.md` (правила для агентов-разработчиков), `llms.txt` (краткий справочник API), навык `integrations/claude-skill/SKILL.md`.
- **Голос** (`lostwave.voice`, формантный синтез в духе Клатта): источник Розенберга с джиттером, шиммером, дыханием и тремором, каскад 5 формант с коартикуляцией, смычные/щелевые/носовые/плавные согласные; выдуманные языки (`language(lang)`: свой набор звуков, слоги, словарь с частыми короткими словами), интонация (понижение к концу фразы, подъём в вопросе, ударения).
  - `speak(text)` - свой «текст» латиницей; `babble(dur, lang)` - сгенерированная речь; `sing(notes)` - пение с легато, портаменто, вибрато и вдохами (стили folk, classical, hum, chant); голоса male, female, child, old, creature; манеры calm, angry, scared, sad, pray, mumble; шёпот, «за стеной».
  - Пресеты `speech`, `murmur` (толпа при `voices` > 1), `humming`.
  - Музыка: инструмент `voice` (секвенсор поёт его ноты целыми фразами), `compose(..., vocal="female", vocal_style=..., lang=...)` добавляет стем `vocal` в любой стиль; новый стиль **`ballad`** - песня целиком (вступление, куплет, припев, куплет, припев, кода), припев повторяется теми же словами.
  - CLI: `lostwave say`, `song --vocal/--vocal-style/--lang`; MCP: инструмент `speak`, `vocal` в `compose_song`; MIDI: голос - программа GM 54 (Voice Oohs).
  - Слов разобрать нельзя по построению; вблизи голос звучит синтетически.
- `tools/bench.py` - замер скорости рендера; переменная окружения `LOSTWAVE_THREADS` (1 - рендер треков песни без потоков).

### Изменено
- Без `lufs` поведение прежнее (нормализация по пику). Публичный API не сломан.
- Демо-страница: описания `impact` и `stinger` приведены к новым моделям (были описания старых).
- **Рендер музыки быстрее в 2.3 раза** (5 стилей по 16 тактов: 42.7 → 18.5 с на 16-ядерном CPU; на 4 потоках 19.5 с, в один поток 29.2 с, то есть 1.5×):
  - `osc.modal`: много длинных мод (фортепиано, колокол) считаются блоками одним матричным умножением вместо lfilter на каждую моду (piano_lament 14.3 → 3.0 с);
  - треки песни рендерятся параллельно в потоках; результат побитово тот же при любом числе потоков (`LOSTWAVE_THREADS`);
  - спектр IR реверба считается один раз на песню; `scipy.fft` вместо `numpy.fft`;
  - медленный свип фильтра склеивает блоки, пока частота сдвинулась меньше чем на 1/200 октавы (неразличимо на слух);
  - `env.drift` считается на контрольной частоте (каждые 32 сэмпла) с линейной интерполяцией, ошибка < 1e-4;
  - `pan` с постоянной панорамой и дробная часть фазы в осцилляторах (`x - floor(x)` вместо `x % 1.0`) - побитово то же, но быстрее.
  - Из-за `modal`, свипа и `drift` звук при тех же seed отличается от 0.2.0 на уровне ~1e-4..1e-3 (на слух неразличимо); внутри одной версии воспроизводимость побитовая, как и раньше.
  - numba не добавлен: ускоренный путь давал бы другие числа, чем путь без numba, и один seed звучал бы по-разному у разных пользователей.

## [0.2.0] - 2026-12-08

Пакет переименован: `sfxlab` → **`lostwave`** (`import lostwave as lw`, `python -m lostwave`).

### Добавлено
- **Музыкальный движок `lostwave.music`**:
  - `theory`: `midi()`/`hz()`, 8 гамм, `Scale.note/chord/contains`, аккорды triad/seventh/sus2/sus4/power/cluster/add9, марковские прогрессии в мрачном ключе, голосоведение `voice_lead`, эвклидовы ритмы `euclid`;
  - `instruments`: pad, strings, choir, music_box, felt_piano, pluck, bass, sub, stab + kick, snare, hat_closed, hat_open, tom_low, tom_mid, clang, rim, industrial_hit, riser;
  - `sequencer`: `Note`, `Track`, `Song`; стемы с общим реверб-send (сумма стемов == микс), бесшовные петли ровно `loop_samples` сэмплов с заворотом хвостов, humanize, swing, экспорт `mix.wav` + `stems/*.wav` + `song.json`;
  - `compose`: мотив → развитие → фразы A A′ B cad, привязка сильных долей к аккордовым тонам, помеченные «неправильные» ноты; стили `dark_ambient`, `music_box_lullaby` (3/4, с расстройкой), `industrial_pulse`, `tension_chase`, `piano_lament`.
- **`lostwave.sample`**: загрузка WAV, `underlay` (запись слоем под синтез), гранулярные `granular`/`variants`, реальные IR `load_ir`/`convolve`; `fx.reverb(ir=...)`, `Song(ir=...)`.
- CLI: `styles`, `song <style> --seed --bars --bpm --key --scale --stems --loop/--no-loop`, `--sr` для SFX; точка входа `lostwave`.
- `io.read_wav`, `write_wav(sr=...)` с ресемплингом; `fx.dc_block`; `core.periodic`; `core.check_positive`.
- Тесты pytest, конфиг ruff, превью-спектрограммы в `docs/`, примеры `with_sample.py` и `song_by_hand.py`.
- Типы и русские докстринги в публичных функциях.
- **`lostwave pack --engine ue5|godot|unity`** (`lostwave.pack.build`): SFX с вариантами и музыка со стемами, разложенные
  по папкам в стиле движка, `song.json` у каждой песни и `manifest.json` в корне. В `song.json` теперь есть поле `mix`.
- Руководства по движкам `docs/ue5.md`, `docs/godot.md`, `docs/unity.md` и скрипты `integrations/` (GDScript,
  C#; в движках пока не проверены).
- Демо-страница для GitHub Pages (`docs/index.html`, `tools/build_demo.py`): все пресеты × 3 seed, все стили
  с переключением стемов, спектрограммы; 30-секундное видео (`tools/make_video.py`, ffmpeg); social preview
  (`tools/make_social.py`).
- Публикуемый `pyproject.toml` (classifiers, keywords, URLs, `py.typed`), GitHub Actions: CI (ruff + pytest на
  Linux/Windows/macOS × Python 3.10–3.13, проверка wheel в чистом окружении) и релиз на PyPI по тегу через
  Trusted Publishing (`docs/publishing.md`).
- README на английском (русский: `README.ru.md`), CONTRIBUTING, CODE_OF_CONDUCT, шаблоны issues.
- Лицензия звука: всё, что генерирует lostwave, — CC0 1.0.

### Изменено по итогам прослушивания
- Пресет `creak` переименован в **`rope`**: как скрип двери модель не убеждала, а как трение верёвки о деревянный
  блок (`wood`) и стального троса о металлический блок (`metal`) — да. Новая модель: острые срывы трения, зерно
  15–45 Гц, плотное задемпфированное тело без гласных формант.
- `impact`: физическая модель (импульс контакта + десятки мод конструкции + дребезг) вместо синуса с падением высоты.
- `stinger`: обратная реверберация → пауза → удар → смычок по металлу вместо шумового райзера и кластера пил.
- `music_box_lullaby`: новая мелодия по фразам «вопрос–ответ» в натуральном миноре (`lullaby_melody`),
  постоянная расстройка язычков, `wrong=0` по умолчанию.

### Исправлено
- Петли `drone`/`ambience`: провал громкости в зоне кроссфейда до −13 дБ (низкие тона гасили друг друга). Теперь подбирается точка шва по фазе и делается кроссфейд с поправкой на корреляцию (провал ≤ ~2 дБ, это естественный дрейф).
- `osc.noise` pink/brown: DC-бин и инфразвук усиливались (`f[0] = f[1]`) и съедали запас по пику. Теперь DC обнулён, наклон действует от 20 Гц.
- DC-смещение в пресетах (fluorescent до −15 дБ относительно RMS, ambience −21 дБ): `dc_block` в финале.
- Обрывы модальных хвостов (щелчки) у `impact` (metal) и `footstep` (metal), обрыв визга `stinger`.
- `impact(dur=...)` раньше ни на что не влиял.
- Свип-фильтры: выбросы до ×20 при быстрых свипах и скачках частоты с высоким Q (адаптивные блоки + ограничение скорости изменения).
- `env.adsr`: переполнение exp и отсутствие release, если `a + d + r > dur`; огибающая не доходила до нуля на последнем сэмпле.
- `env.points` с одной точкой, `env.lfo` с кривой другой длины, захардкоженные 48000 в `env`.
- `bell` с `dur < 0.03` падал (сложение массивов разной длины); `whisper` с коротким `dur` или `voices=0`; бесконечный цикл у `heartbeat`/`breath` при отрицательном темпе. Добавлена валидация `dur`, `bpm`, `size`, `material`, `surface` и других параметров.
- `drip(room=0)` и `rope/impact(room=0)` теперь моно (сухие 3D-звуки).
- `write_wav`: pad-байт для нечётной длины данных (24 бит моно), корректный fmt/fact для 32-бит float, проверка формы сигнала.
- CLI: `--set loop=false` раньше давал строку `"false"` (истина), `all` игнорировал `--seed`, вывод падал с UnicodeEncodeError в консоли Windows.

## [0.1.0]

- Первая версия `sfxlab`: 14 пресетов, кирпичики osc/env/fx/core, CLI.
