# Lab 5: AlexNet-style CNN on CIFAR-100

## Описание

Самостоятельный цикл обучения FP32-сети: cuDNN для свёрток, ReLU и MaxPool, cuBLAS для
линейных слоёв. LayerNorm, softmax/cross-entropy, SGD и compaction реализованы на CUDA.
PyTorch используется только в отдельном эталоне, не при запуске `submission`.

| Этап | Размер без батча (NCHW для свёрток) |
| --- | --- |
| RGB-вход | `3×32×32` |
| Conv 1 + ReLU + MaxPool | `16×16×16` |
| Conv 2 + ReLU + MaxPool | `32×8×8` |
| Conv 3 + ReLU | `48×8×8` |
| Conv 4 + ReLU | `48×8×8` |
| Conv 5 + ReLU + MaxPool | `64×4×4` |
| Flatten | `1024` |
| Linear 1 + LayerNorm + ReLU | `128` |
| Linear 2 + ReLU | `64` |
| Linear 3 | `100` логитов |

Свёртки `3×3`, stride 1, padding 1; pooling `2×2`, stride 2. Сужение каналов и линейных
слоёв уменьшает размер активаций и стоимость шага. LayerNorm нормализует 128 признаков
каждого объекта отдельно; дисперсия делится на 128, `epsilon=1e-5`. Обратный проход
считает производные по входу, `gamma` и `beta`. CE считается из логитов через log-sum-exp
с вычитанием максимума, объединённый backward даёт `(p − one_hot) / B`, где `B` — фактический
размер батча. Буферы повторно используются; общий workspace свёрток ограничен 16 МиБ.

В `eval` GPU строит маску ошибок по предсказаниям. Blelloch exclusive scan обрабатывает
блоки по 512 элементов, рекурсивно сканирует суммы блоков и прибавляет смещения на GPU.
GPU scatter записывает индексы по позициям префикса, сохраняя исходный порядок. На CPU
читаются итоговое количество и ровно столько индексов.

## Окружение

Требуется Linux или WSL2 с доступом к NVIDIA GPU, CMake ≥ 3.24, компилятор C++17 с
`std::from_chars` для `float` (например, GCC ≥ 11), CUDA Toolkit с `nvcc` и cuBLAS, cuDNN
с заголовками и C API. Для эталона нужны Python ≥ 3.10, NumPy и PyTorch; для профиля —
Nsight Systems. Профилирование и повторные проверки выполнены в WSL2 на NVIDIA GeForce
RTX 5070 Ti, драйвер 616.92, CUDA Toolkit 13.1.115, cuDNN 9.29.0, cuBLAS 13.2.2.2,
GCC 13.3.0, CMake 3.28.3 и Nsight Systems 2025.5.2.

```bash
nvidia-smi
nvcc --version
c++ --version
cmake --version
```

## Компиляция

Из каталога `works/Glebbot/lab5` в WSL:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target submission
```

Если cuDNN установлен нестандартно, добавьте `-DCUDNN_ROOT=/путь/к/cudnn` при конфигурировании.
`CUDNN_ROOT` должен содержать заголовки и библиотеку cuDNN, совместимую с CUDA и GPU.

## Запуск

```bash
./build/submission --help
./build/submission --mode train --input data/train.bin --output data/model.ckpt
./build/submission --input data/test.bin --output data/predictions.txt
./build/submission --mode eval --input data/test.bin --output data/predictions.txt \
  --errors data/errors.txt
```

Вход — CIFAR-100 BIN без заголовка: coarse, fine, затем три плоскости RGB, 3074 байта на
запись. Выход `eval` содержит класс `0–99` на строку. `--errors` пишет отдельно нулевые
индексы несовпадений, по одному на строку. Выходы не могут совпадать с входом или весами
(включая ссылки); предсказания пишутся в обычный файл. `0` — успех, `1` — ошибка выполнения,
записи или конфликт путей, `2` — неверный вход, чекпоинт или аргументы.

Оба режима принимают `--batch-size` (1–128). В `train` доступны `--epochs` или `--steps`,
`--validation`, `--seed`, `--lr`,
`--no-shuffle` и диагностические `--dump-initial`, `--dump-validation`, `--dump-activations`.
Последний пишет подряд тензоры первого батча в little-endian FP32: выходы этапов Conv 1–5,
Linear 1, LayerNorm с ReLU, Linear 2 с ReLU и логиты.

## Проверка корректности

```bash
cmake --build build --target lab5_ops_check lab5_model_check
ctest --test-dir build --output-on-failure
python3 tests/smoke.py --binary build/submission
python3 tests/reference.py check-step --executable build/submission \
  --input data/cifar-100-binary/train.bin --batch-size 8 --lr 0.03
```

| Вход и режим | Ожидается | Фактически |
| --- | --- | --- |
| `lab5_ops_check`: FP32-тензоры, включая крупные логиты и хвостовые размеры | LayerNorm, CE и градиенты согласуются с CPU-эталоном и конечными разностями | Пройдено в WSL (`ctest`) |
| `lab5_ops_check`: пустая, нулевая, единичная, случайная и многоблочная маски | Список и длина совпадают с эталоном | Пройдено в WSL (`ctest`) |
| `lab5_model_check`: 2 синтетических объекта | Градиенты выбранных весов Conv/Linear совпадают с конечными разностями в пределах допуска | Пройдено в WSL (`ctest`) |
| `reference.py check-step`: первые 8 записей train, LR 0,03, одинаковые веса | Промежуточные тензоры, loss и градиенты шага согласуются с PyTorch | PyTorch 2.15.0+cpu: loss 4,723022 против 4,72302 в CUDA; максимальное расхождение тензоров 8,53×10⁻⁶; за допуском 0 из 213 668 градиентов |
| `smoke.py`: синтетические пары `train → eval`, битые файлы и ссылки | Соблюдение форматов, кодов возврата и локального критерия качества | Пройдено: на каждой из двух пар 0 ошибок из 48, у константы 36 из 48 |
| Первые 32 записи train: 80 эпох, батч 8, LR 0,005, затем `eval` на них же | Сильное падение loss и рост train top‑1, загрузка весов сохраняет результат | После загрузки весов: loss 0,0116636, top‑1 100%, ошибок 0 |

Численные допуски заданы в тестах. Синтетическая локальная проверка не заменяет GPU-проверку
курса (1 CPU, 1024 МиБ RAM, 60 с на процесс, не более 512 МиБ VRAM).

## Результаты

Основной прогон: 16 эпох, батч 64, seed 42, начальный LR `0,005`, split 45 000/5 000.
Время обучения до оптимизации — **19,0646 с** (`fit_seconds` включает validation, но не чтение данных
и запись checkpoint). Train — показатели на батчах в процессе обновления весов,
validation — с весами на конец эпохи.

| Эпоха | Train loss | Train top‑1 | Validation loss | Validation top‑1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,44798 | 3,71% | 4,13179 | 8,54% |
| 2 | 3,75560 | 12,71% | 3,51008 | 15,80% |
| 3 | 3,33888 | 18,78% | 3,22376 | 21,32% |
| 4 | 3,06392 | 24,10% | 3,09217 | 23,96% |
| 5 | 2,82910 | 28,80% | 2,87701 | 27,66% |
| 6 | 2,63953 | 32,28% | 2,81457 | 29,18% |
| 7 | 2,47737 | 35,64% | 2,75706 | 30,82% |
| 8 | 2,31937 | 39,01% | 2,63601 | 32,76% |
| 9 | 2,19356 | 41,99% | 2,55412 | 35,66% |
| 10 | 2,06433 | 44,94% | 2,58836 | 35,76% |
| 11 | 1,94380 | 47,59% | 2,56359 | 36,20% |
| 12 | 1,83200 | 50,22% | 2,53743 | 37,42% |
| 13 | 1,72756 | 52,89% | 2,53487 | **37,78%** |
| 14 | 1,64199 | 55,24% | 2,53762 | 37,74% |
| 15 | 1,57527 | 56,88% | 2,54638 | 37,66% |
| 16 | 1,52500 | 58,19% | 2,56641 | 37,66% |

На официальном CIFAR-100 test из сохранённых весов **16-й эпохи**: loss **2,56525**,
top‑1 **37,69%** (3769 из 10 000), ошибок **6231**.

Для сравнения, в отдельном 40-эпоховом прогоне с тем же начальным LR train top‑1 к концу
выросла до 99,38%, а validation top‑1 упала до 34,96% и validation loss выросла до 4,40301.
На test этот чекпоинт дал 34,22% top‑1 и loss 4,3652; время обучения — 49,2259 с.

### Сравнение с PyTorch на GPU

Обе реализации обучались 16 эпох в FP32 с одинаковой архитектурой, начальными весами,
разбиением 45 000/5 000, батчем 64 и косинусным спадом LR `0,005 → 0,0005`.
Порядок батчей различался: реализации используют разные алгоритмы перемешивания.

| Метрика после 16 эпох | C++/CUDA | PyTorch GPU |
| --- | ---: | ---: |
| Train loss | 1,52500 | 1,52184 |
| Train top‑1 | 58,19% | 58,30% |
| Validation loss | 2,56641 | 2,63550 |
| Validation top‑1 | 37,66% | 36,38% |
| Test loss | 2,56525 | 2,63521 |
| Test top‑1 | 37,69% | 36,38% |
| Время обучения с validation | 19,0646 с | 44,9763 с |

В этом прогоне C++/CUDA завершил обучение в 2,36 раза быстрее, а test top‑1 оказался
выше на 1,31 п. п. 

## Профилирование и оптимизация

Профиль Nsight Systems 2025.5.2: 100 шагов, батч 64, seed 42, начальный LR `0,005`.
В исходной реализации медиана полного шага — **1,542 мс**. Первый шаг с инициализацией
занял около 756 мс; для сравнения рабочего шага используем медиану, а не среднее.

| Диапазон NVTX | Медиана исходной реализации, мс |
| --- | ---: |
| Полный шаг | 1,542 |
| Подготовка батча | 0,042 |
| H2D и настройка батча | 0,127 |
| Forward | 0,579 |
| Cross-entropy | 0,004 |
| Backward | 0,528 |
| Momentum SGD | 0,006 |
| Сбор метрик | 0,222 |

Диапазоны фаз измеряют время на стороне хоста, включая постановку CUDA-операций в очередь;
это не сумма времени GPU-ядер. В отчёте GPU-ядер прямое ядро свёртки заняло 24,9% их
суммарного времени, а `calc_bias_diff_nchw_packed` — **12,4%**: 7,155 мс за 500 запусков
(около 71,5 мкс на полный тренировочный шаг).

В новом варианте градиент bias каждой свёртки считается двухэтапной CUDA-редукцией:
восемь блоков на канал суммируют участки по `N, H, W`, затем итоговое ядро складывает
восемь частичных сумм. Буфер занимает до 2 КиБ и использует уже выделенный workspace;
математика и FP32 не меняются. `LAB5_CUDNN_BIAS_BACKWARD=ON` возвращает исходную реализацию
для A/B-сравнения. Первые две пары сняты в противоположном порядке: cuDNN → CUDA,
затем CUDA → cuDNN. В третьей паре повторён порядок cuDNN → CUDA. Для `dbias`
суммируется время всех запусков ядра cuDNN или обоих собственных ядер (включая все
специализации `ConvBiasPartials`).

| Замер | GPU-время `dbias` за 100 шагов, cuDNN → CUDA | Медиана полного шага, cuDNN → CUDA | Снижение медианы шага |
| --- | ---: | ---: | ---: |
| 1 | 7,213 → 0,993 мс | 1,751 → 1,465 мс | 16,4% |
| 2 | 7,214 → 1,000 мс | 1,954 → 1,922 мс | 1,6% |
| 3 | 7,267 → 1,177 мс | 1,892 → 1,696 мс | 10,4% |

Во всех трёх парах `dbias` ускорился в **6,2–7,3 раза**. В третьей паре медиана backward
также снизилась с **0,755 до 0,610 мс** (на 19,2%). Выигрыш полного шага меньше и меняется
между прогонами. Первый шаг третьего замера cuDNN занял 2,745 с, поэтому `fit_seconds`
этих коротких прогонов не подходит для оценки ускорения рабочего шага.

В первых двух парах пик отслеживаемых GPU-аллокаций составил **101,72 МиБ** в обоих
вариантах. Он получен по событиям аллокаций Nsight, не включает неотслеживаемые расходы
контекста и не равен полной VRAM процесса. Для третьей пары этот пик не вычислялся.
Увеличение батча увеличивает память под активации и градиенты; все A/B-замеры сделаны
при батче 64, короткий режим раннера использует батч 16. Сравнение скорости и качества
при разных размерах батча не проводилось. Оптимизация сохраняет FP32, но меняет порядок
суммирования, поэтому проверяется совпадение в допуске, а не побитовое равенство.

При батче 64 промежуточные тензоры и loss после оптимизации совпали с PyTorch в допуске;
за численным допуском — **0 из 213 668 градиентов**, максимальная абсолютная ошибка
для `dbias` свёрток — 8,93×10⁻⁸. Полный 16-эпоховый эксперимент после оптимизации
не повторялся: test-метрики выше относятся к исходному чекпоинту.

```bash
D=data/cifar-100-binary
cmake -S . -B build/bias-cudnn -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native -DLAB5_NVTX=ON -DLAB5_CUDNN_BIAS_BACKWARD=ON
cmake -S . -B build/bias-cuda -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=native -DLAB5_NVTX=ON -DLAB5_CUDNN_BIAS_BACKWARD=OFF
cmake --build build/bias-cudnn --parallel --target submission
cmake --build build/bias-cuda --parallel

P=$(mktemp -d build/bias-profile-XXXXXX)
for mode in cudnn cuda; do
  nsys profile --trace=cuda,nvtx --cuda-memory-usage=true -o "$P/$mode" \
    "./build/bias-$mode/submission" --mode train --input "$D/train.bin" \
    --output "$P/$mode.ckpt" --steps 100 --batch-size 64 --seed 42 --lr 0.005
  nsys stats --report nvtx_pushpop_sum,cuda_gpu_kern_sum "$P/$mode.nsys-rep"
done

ctest --test-dir build/bias-cuda --output-on-failure
python3 tests/reference.py check-step --executable build/bias-cuda/submission \
  --input "$D/train.bin" --batch-size 64 --lr 0.005
./build/bias-cuda/lab5_ops_check --time-scan
```

Сравнить суммарное время `calc_bias_diff_nchw_packed` с суммой времени `ConvBiasPartials`
и `ConvBiasFinalize` всех специализаций, а также медиану `train step` и пиковую VRAM.
Для оценки шума повторить измерение. Scan/compaction измерен отдельно: **2,890 мс** на
1 048 576 элементов (261 879 выбрано), включая аллокации и копирование.

## Выводы

С батчем 64 и seed 42 начальный LR `0,03` оставил validation top‑1 на уровне 0,68% после
пяти эпох, а LR `0,005` в таком же пятиэпоховом прогоне дал 25,54%. В основном прогоне
с LR `0,005` модель достигла 37,69% на test. В 40-эпоховом прогоне разрыв между train и
validation вырос и качество на test снизилось, что указывает на переобучение. Новая
редукция ускорила `dbias` в 6,2–7,3 раза; медиана полного шага снизилась на 1,6–16,4%
в трёх парах замеров. Локальные синтетические проверки пройдены, но запуск на раннере
курса этими замерами не подтверждён.

## Воспроизводимость

### Данные

[CIFAR-100 binary](https://www.cs.toronto.edu/~kriz/cifar.html), официальный архив:

```bash
mkdir -p data
wget -O data/cifar-100-binary.tar.gz https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz
tar -xzf data/cifar-100-binary.tar.gz -C data
```

### Параметры обучения

Пиксели приводятся к `[-1, 1]` формулой `2*x/255-1`, статистики по данным не считаются.
По умолчанию seed `42`, He-инициализация для Conv/Linear, `gamma=1`, biases и `beta=0`,
768 шагов, батч 16, validation 0, momentum SGD `0,9` без weight decay, косинусный спад
LR `0,03 → 0,003`. Seed управляет разбиением и перемешиванием. Хвостовой батч не отбрасывается.
В основном эксперименте: 16 эпох, батч 64, split 45 000/5 000 из train,
косинусный спад LR `0,005 → 0,0005`. Параметры подбираются по validation, официальный
test — только для итоговой оценки.

### Загрузка весов

Получить веса командой `train` ниже. Версия 1 (`GLB5FP32`) хранит число параметров и
FP32-тензоры модели в little-endian; датасет и состояние SGD не входят. `eval` загружает
`model.ckpt` из каталога своего `--input` без обновления параметров.

### Полный запуск

После разделов «Данные» и «Компиляция». Для воспроизведения приведённых метрик до
оптимизации при конфигурировании `build` добавьте `-DLAB5_CUDNN_BIAS_BACKWARD=ON`.
В обычной сборке оставьте значение `OFF`.

```bash
D=data/cifar-100-binary
./build/submission --mode train --input "$D/train.bin" --output "$D/model.ckpt" \
  --epochs 16 --batch-size 64 --validation 5000 --seed 42 --lr 0.005 \
  --dump-initial build/initial.ckpt --dump-validation build/validation.txt | tee build/train.log
./build/submission --input "$D/test.bin" --output build/predictions.txt \
  --errors build/errors.txt --batch-size 64 | tee build/eval.log
```

Проверка переобучения (не итоговая оценка на test):

```bash
mkdir -p build/overfit
dd if="$D/train.bin" of=build/overfit/train.bin bs=3074 count=32 status=none
./build/submission --mode train --input build/overfit/train.bin \
  --output build/overfit/model.ckpt --epochs 80 --batch-size 8 --seed 42 --lr 0.005
./build/submission --input build/overfit/train.bin --output build/overfit/predictions.txt
```

Сравнение с PyTorch (установить NumPy и сборку PyTorch для своей CUDA по инструкции PyTorch):

```bash
python3 tests/reference.py eval --device cuda:0 --input "$D/test.bin" \
  --cpp-predictions build/predictions.txt
python3 tests/reference.py train --device cuda:0 --input "$D/train.bin" \
  --output build/reference.ckpt --initial-weights build/initial.ckpt \
  --validation-indices build/validation.txt --epochs 16 --batch-size 64 --seed 42 --lr 0.005
python3 tests/reference.py eval --device cuda:0 --input "$D/test.bin" --weights build/reference.ckpt
```

Полный эксперимент использует те же исходные веса, разбиение, гиперпараметры и расписание LR;
порядок перемешивания в NumPy и C++ различается. Датасет, веса и профили в Git не добавляются.
