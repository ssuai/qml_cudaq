# CUDA-Q 예제 노트북: *Machine Learning with Quantum Computers*

[한국어](#cuda-q-예제-노트북-machine-learning-with-quantum-computers) · [English](#english)

교재 *Machine Learning with Quantum Computers*(Maria Schuld, Francesco Petruccione, Springer 2021)의 **Example N.M**마다 하나씩 만든 [CUDA-Q](https://nvidia.github.io/cuda-quantum/) 실습 노트북입니다. 교재가 있어야 내용을 따라갈 수 있습니다.

## 1. 빠른 시작

**시뮬레이터:** 노트북은 기본으로 [nudaq](https://github.com/ssuai/nudaq)에서 실행됩니다. nudaq는 numpy로 만든 CUDA-Q 대용품으로, 이 노트북들에서는 같은 결과를 내지만 실제 CUDA-Q는 아닙니다.
- 첫 코드 셀이 nudaq가 없으면 설치하고(몇 초), 설정 셀이 `import nudaq as cudaq`로 불러옵니다. API가 같아서 그 아래 코드는 두 경우 모두 똑같습니다. 설정 셀은 쓰는 패키지와 버전을 `nudaq 0.2.0 | target: nudaq-numpy`처럼 출력합니다.
- **실제 CUDA-Q로 실행하려면** 첫 코드 셀의 `USE_CUDAQ`를 `True`로 바꾸거나 환경 변수 `USE_CUDAQ=1`을 주세요. CUDA-Q가 없으면 그 셀이 설치합니다(1분쯤 걸림). Colab에서 설치한 뒤 `import cudaq`가 실패하면 런타임을 다시 시작하고 다시 실행하세요.

**Google Colab:** 아래 표의 *Open in Colab* 버튼을 누르고 위에서부터 차례로(Run All) 실행하세요.

**내 컴퓨터:**

```bash
git clone https://github.com/ssuai/qml_examples.git && cd qml_examples
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyterlab
jupyter lab ex3-9_grover_search.ipynb
```

- **CUDA-Q 설치 환경** (`USE_CUDAQ`를 쓸 때)
  - pip 휠은 Linux(x86_64, aarch64)와 Apple silicon macOS에서 설치됩니다.
  - Intel Mac과 Windows에서는 Colab, WSL2(Ubuntu), NVIDIA의 CUDA-Q Docker 이미지 중 하나를 쓰세요.
  - 노트북은 `set_target`을 호출하지 않습니다. GPU가 있으면 GPU 시뮬레이터, 없으면 CPU 시뮬레이터로 실행됩니다.
- **실행 방법:** 노트북에는 nudaq로 한 번 실행한 출력(그림 포함)이 저장되어 있어서, GitHub에서 바로 결과를 볼 수 있습니다. 직접 실행할 때는 위에서부터 차례로(Run All) 실행하세요.
- **실행 시간:** 노트북 하나가 노트북 PC의 CPU에서 대략 2분 안에 끝나도록 만들었습니다. 예제 2.1과 2.2는 `observe` 호출이 많아 조금 더 걸립니다.

## 2. 노트북 목록

파일 이름은 `ex<장>-<예제 번호>_<핵심어>.ipynb` 형식입니다. 예제 3.10은 `ex3-10_matrix_inversion.ipynb`입니다.
1, 6, 8, 9장에는 번호 붙은 예제가 없어서 노트북도 없습니다. 교재 그림은 `figures/`에 있습니다.

| 예제 | 노트북 | 내용 | Colab |
|---|---|---|---|
| 2.1 | [`ex2-1_image_recognition`](ex2-1_image_recognition.ipynb) | 이미지 인식 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-1_image_recognition.ipynb) |
| 2.2 | [`ex2-2_time_series`](ex2-2_time_series.ipynb) | 시계열 예측 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-2_time_series.ipynb) |
| 2.3 | [`ex2-3_hypothesis_guessing`](ex2-3_hypothesis_guessing.ipynb) | 가설 추측 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-3_hypothesis_guessing.ipynb) |
| 2.4 | [`ex2-4_board_games`](ex2-4_board_games.ipynb) | 보드게임 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-4_board_games.ipynb) |
| 2.5 | [`ex2-5_xor_function`](ex2-5_xor_function.ipynb) | XOR 함수 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-5_xor_function.ipynb) |
| 2.6 | [`ex2-6_concentric_circles`](ex2-6_concentric_circles.ipynb) | 동심원 데이터 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-6_concentric_circles.ipynb) |
| 3.1 | [`ex3-1_particle_box`](ex3-1_particle_box.ipynb) | 상자 속 입자 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-1_particle_box.ipynb) |
| 3.2 | [`ex3-2_weather_markov`](ex3-2_weather_markov.ipynb) | 날씨의 확률적 기술 (마르코프 연쇄) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-2_weather_markov.ipynb) |
| 3.3 | [`ex3-3_entangling_circuit`](ex3-3_entangling_circuit.ipynb) | 얽힘 회로 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-3_entangling_circuit.ipynb) |
| 3.4 | [`ex3-4_binary_representation`](ex3-4_binary_representation.ipynb) | 기저 인코딩 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-4_binary_representation.ipynb) |
| 3.5 | [`ex3-5_amplitude_encoding`](ex3-5_amplitude_encoding.ipynb) | 진폭 인코딩 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-5_amplitude_encoding.ipynb) |
| 3.6 | [`ex3-6_time_evolution`](ex3-6_time_evolution.ipynb) | 시간 진화 인코딩 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-6_time_evolution.ipynb) |
| 3.7 | [`ex3-7_hamiltonian_encoding`](ex3-7_hamiltonian_encoding.ipynb) | 해밀토니안 인코딩 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-7_hamiltonian_encoding.ipynb) |
| 3.8 | [`ex3-8_intractable_search`](ex3-8_intractable_search.ipynb) | 다루기 어려운 문제: 금고 열기 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-8_intractable_search.ipynb) |
| 3.9 | [`ex3-9_grover_search`](ex3-9_grover_search.ipynb) | 2큐비트 그로버 탐색 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-9_grover_search.ipynb) |
| 3.10 | [`ex3-10_matrix_inversion`](ex3-10_matrix_inversion.ipynb) | 양자 역행렬 루틴(HHL) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-10_matrix_inversion.ipynb) |
| 3.11 | [`ex3-11_energy_estimation`](ex3-11_energy_estimation.ipynb) | 에너지 기댓값 추정 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-11_energy_estimation.ipynb) |
| 3.12 | [`ex3-12_qaoa_hamiltonian`](ex3-12_qaoa_hamiltonian.ipynb) | QAOA 비용 해밀토니안 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-12_qaoa_hamiltonian.ipynb) |
| 4.1 | [`ex4-1_state_preparation`](ex4-1_state_preparation.ipynb) | 상태 준비 (Möttönen 등) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex4-1_state_preparation.ipynb) |
| 5.1 | [`ex5-1_quine_mccluskey`](ex5-1_quine_mccluskey.ipynb) | Quine–McCluskey 불 함수 압축 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex5-1_quine_mccluskey.ipynb) |
| 5.2 | [`ex5-2_single_qubit_gate`](ex5-2_single_qubit_gate.ipynb) | 신경망 층으로서의 단일 큐비트 게이트 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex5-2_single_qubit_gate.ipynb) |
| 5.3 | [`ex5-3_controlled_gate`](ex5-3_controlled_gate.ipynb) | 신경망 층으로서의 제어 게이트 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex5-3_controlled_gate.ipynb) |
| 7.1 | [`ex7-1_grover_sparse_superposition`](ex7-1_grover_sparse_superposition.ipynb) | 희소 데이터 중첩에서의 그로버 탐색 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex7-1_grover_sparse_superposition.ipynb) |
| 7.2 | [`ex7-2_ventura_martinez`](ex7-2_ventura_martinez.ipynb) | Ventura–Martinez 그로버 탐색 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex7-2_ventura_martinez.ipynb) |
| 7.3 | [`ex7-3_bayesian_net`](ex7-3_bayesian_net.ipynb) | 베이지안 망 양자 모델 준비 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex7-3_bayesian_net.ipynb) |

## 3. 노트북 구성

노트북 본문은 영어로 작성했고, 대체로 아래 순서를 따릅니다.

1. **제목과 학습 목표:** 예제가 교재의 어느 절에 속하는지, 무엇을 보게 되는지 소개합니다.
2. **설정:** 패키지를 불러오고, 쓰는 패키지(nudaq 또는 cudaq)의 버전과 실행 타깃을 출력하고, 난수 시드를 고정합니다.
3. **교재 설정과 핵심 수식:** 예제의 설정을 풀어 쓰고 사용할 수식을 정리합니다.
4. **numpy 기준 계산:** 교재의 수치를 numpy로 재현합니다.
5. **CUDA-Q 구현:** `@cudaq.kernel`로 회로를 만들고 `cudaq.draw`로 그립니다. 그다음 `get_state`, `sample`, `observe` 중 필요한 것으로 결과를 얻습니다.
6. **검증:** `assert`로 CUDA-Q 결과가 교재와 numpy 계산에 맞는지 확인합니다.
7. **시각화:** 노트북마다 그림이 3개 이상 있습니다. 예를 들면 다음과 같습니다.
   - 연산 전후의 진폭·확률 막대그래프
   - 블로흐 구
   - 행렬 히트맵
   - 파라미터 스윕
   - 결정 경계
   - 샘플링 히스토그램
8. **Explore:** 파라미터, 샷 수, 입력을 바꿔 볼 수 있는 셀입니다.
9. **Key takeaways:** 핵심 정리입니다.

**교재 예제가 개념적이거나 순수 고전적인 경우:** 이미지 인식, 보드게임, 금고 열기, Quine–McCluskey가 여기에 해당합니다. 이런 노트북은 먼저 고전적인 아이디어를 numpy로 보여 줍니다. 이어서 교재의 양자 방법과 이어지는 작은 CUDA-Q 예시를 덧붙이고, 그 부분이 교재 내용을 넘어선다는 점을 Markdown으로 밝혀 두었습니다.

**교재 오류:** 노트북은 강의 자료 저장소의 `chapters/ERRATA.md`에 정리한 수정값을 따릅니다. 인쇄본 값과 다른 곳에는 짧은 메모를 달았습니다.

## 4. 큐비트 순서 (주의)

| 대상 | 순서 |
|---|---|
| 교재 | $\|q_0 q_1 \dots q_{n-1}\rangle$, $q_0$이 최상위 비트 |
| `cudaq.sample` 비트열, `state.amplitude("01")` | 교재와 같음: 큐비트 0이 맨 왼쪽 |
| `np.array(cudaq.get_state(...))` | **리틀 엔디언**: 인덱스 $=\sum_q b_q 2^q$, 큐비트 0이 최하위 비트 |
| `cudaq.qvector(amplitudes)`의 입력 | 리틀 엔디언 |
| `cudaq.register_operation`의 행렬 | 첫 대상 큐비트가 최상위 비트 |

상태 벡터를 교재 순서로 보여 주는 노트북에는 다음 함수가 들어 있습니다.

```python
def textbook_state(kernel, *args):
    v = np.array(cudaq.get_state(kernel, *args))      # CUDA-Q 순서: 큐비트 0 = 최하위 비트
    n = int(round(np.log2(v.size)))
    return v.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
```

## 5. CUDA-Q 커널 작성 규칙

노트북을 고치거나 새 예제를 추가할 때 지킬 점입니다. CUDA-Q 커널은 일반 Python이 아니라 컴파일되는 부분집합입니다.

- **인자:** 모든 인자에 타입을 적습니다(`int`, `float`, `list[float]`, `cudaq.qview` 등).
  - numpy 배열 대신 `arr.tolist()`로 만든 리스트를 넘깁니다.
  - 기본값 인자는 쓸 수 없습니다.
- **전역 변수:** 커널 안에서 전역 변수를 쓰지 말고 필요한 값은 모두 인자로 넘깁니다.
- **커널 안에서 쓸 수 없는 것:**
  - 리스트 컴프리헨션, 문자열, `print`, 비트 연산
  - `np.array`
  - 스칼라 수학 함수(`sin`, `cos`, `sqrt`, `exp`, `log` 등)를 뺀 numpy 함수
- **측정:** `mz`는 커널의 마지막 연산으로만 씁니다. 측정 결과에 따른 분기와 `reset`은 쓰지 않습니다. `get_state`나 `observe`에 넘기는 커널에는 측정을 넣지 않습니다.
- **이름:** 노트북 전역 이름을 게이트 이름(`x y z h s t rx ry rz r1 u3 swap mz cx …`)과 같게 짓지 않습니다. 예를 들어 `x = ...` 대신 `X_train`, `xs`라고 씁니다.
- **쓰지 않는 API:**
  - `get_unitary`, `exp_pauli`, `set_target`
  - `make_kernel`(빌더 API)
  - `cudaq.vqe`, `cudaq.run`, `cudaq.optimizers`

## 6. 테스트

```bash
pip install -r requirements-dev.txt          # CUDA-Q 없이 nudaq로 실행
python -m pytest                             # 전체 (약 4분)
python -m pytest -m "not execute"            # 정적 검사만 (몇 초)
QML_CUDAQ=real python -m pytest              # 설치된 실제 CUDA-Q로 노트북 실행 (USE_CUDAQ=1)
```

노트북을 고친 뒤에는 `python tools/execute_notebooks.py`로 다시 실행해 저장된 출력을 갱신하세요(nudaq로 실행, 약 4분).

`tests/test_notebooks.py`가 하는 일은 다음과 같습니다. GitHub Actions도 푸시할 때마다 같은 테스트를 nudaq로 실행합니다.
- 모든 교재 예제에 노트북이 하나씩 있는지 확인합니다.
- 파일 이름, 제목, Colab 버튼, `USE_CUDAQ` 전환과 `import nudaq as cudaq`, 그림 링크, 저장된 출력이 오류 없는 한 번의 실행에서 나왔는지, 쓰지 않기로 한 API를 썼는지, 게이트 이름과 같은 전역 이름이 있는지, 그림 수와 Key takeaways가 있는지 확인합니다.
- 노트북을 처음부터 끝까지 실행해 봅니다. 기본값으로는 [nudaq](https://github.com/ssuai/nudaq)를 쓰고, `QML_CUDAQ=real`을 주면 설치된 CUDA-Q를 씁니다. nudaq로 통과해도 실제 CUDA-Q에서 동작한다는 보장은 없습니다.

## 7. 라이선스

노트북과 테스트 코드는 [MIT 라이선스](LICENSE)를 따릅니다. `figures/`의 그림은 교재 *Machine Learning with Quantum Computers*(Springer)의 그림이나 그것을 다시 그린 것으로, MIT 라이선스에 포함되지 않습니다.

---

<a id="english"></a>

# CUDA-Q example notebooks: *Machine Learning with Quantum Computers*

[CUDA-Q](https://nvidia.github.io/cuda-quantum/) notebooks, one for each **Example N.M** in the textbook *Machine Learning with Quantum Computers* (Maria Schuld and Francesco Petruccione, Springer 2021). You need the book to follow them.

## 1. Quick start

**Simulator:** by default the notebooks run on [nudaq](https://github.com/ssuai/nudaq), a numpy stand-in for CUDA-Q. It gives the same results in these notebooks but is not CUDA-Q.
- The first code cell installs nudaq if it is missing (a few seconds), and the setup cell loads it with `import nudaq as cudaq`. The API is the same, so the code below is identical in both cases. The setup cell prints the package and its version, for example `nudaq 0.2.0 | target: nudaq-numpy`.
- **To run on the real CUDA-Q,** set `USE_CUDAQ` to `True` in the first code cell, or set the environment variable `USE_CUDAQ=1`. That cell installs CUDA-Q if it is missing (about a minute). On Colab, if `import cudaq` fails after the install, restart the runtime and run again.

**Google Colab:** click the *Open in Colab* button in the table below and run the notebook top to bottom (Run All).

**Your own computer:**

```bash
git clone https://github.com/ssuai/qml_examples.git && cd qml_examples
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyterlab
jupyter lab ex3-9_grover_search.ipynb
```

- **Where CUDA-Q installs** (when you use `USE_CUDAQ`)
  - The pip wheel installs on Linux (x86_64, aarch64) and on Apple-silicon macOS.
  - On Intel Macs and Windows, use Colab, WSL2 (Ubuntu) or NVIDIA's CUDA-Q Docker image.
  - The notebooks do not call `set_target`. They run on a GPU simulator if a GPU is present, and on a CPU simulator otherwise.
- **How to run:** The notebooks are stored with the outputs (figures included) of one run on nudaq, so you can read the results on GitHub. When you run them yourself, run them top to bottom (Run All).
- **Run time:** Each notebook is designed to finish in about 2 minutes on a laptop CPU. Examples 2.1 and 2.2 take a little longer because they make many `observe` calls.

## 2. Notebooks

File names follow `ex<chapter>-<example>_<keyword>.ipynb`; for example, Example 3.10 is `ex3-10_matrix_inversion.ipynb`.
Chapters 1, 6, 8 and 9 have no numbered examples, so they have no notebooks. The book figures the notebooks show are in `figures/`.

| Example | Notebook | Topic | Colab |
|---|---|---|---|
| 2.1 | [`ex2-1_image_recognition`](ex2-1_image_recognition.ipynb) | Image recognition | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-1_image_recognition.ipynb) |
| 2.2 | [`ex2-2_time_series`](ex2-2_time_series.ipynb) | Time series forecasting | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-2_time_series.ipynb) |
| 2.3 | [`ex2-3_hypothesis_guessing`](ex2-3_hypothesis_guessing.ipynb) | Hypothesis guessing | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-3_hypothesis_guessing.ipynb) |
| 2.4 | [`ex2-4_board_games`](ex2-4_board_games.ipynb) | Board games | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-4_board_games.ipynb) |
| 2.5 | [`ex2-5_xor_function`](ex2-5_xor_function.ipynb) | The XOR function | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-5_xor_function.ipynb) |
| 2.6 | [`ex2-6_concentric_circles`](ex2-6_concentric_circles.ipynb) | Concentric circles | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex2-6_concentric_circles.ipynb) |
| 3.1 | [`ex3-1_particle_box`](ex3-1_particle_box.ipynb) | Particle in a box | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-1_particle_box.ipynb) |
| 3.2 | [`ex3-2_weather_markov`](ex3-2_weather_markov.ipynb) | Stochastic description of the weather (Markov chain) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-2_weather_markov.ipynb) |
| 3.3 | [`ex3-3_entangling_circuit`](ex3-3_entangling_circuit.ipynb) | Entangling circuit | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-3_entangling_circuit.ipynb) |
| 3.4 | [`ex3-4_binary_representation`](ex3-4_binary_representation.ipynb) | Basis encoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-4_binary_representation.ipynb) |
| 3.5 | [`ex3-5_amplitude_encoding`](ex3-5_amplitude_encoding.ipynb) | Amplitude encoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-5_amplitude_encoding.ipynb) |
| 3.6 | [`ex3-6_time_evolution`](ex3-6_time_evolution.ipynb) | Time-evolution encoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-6_time_evolution.ipynb) |
| 3.7 | [`ex3-7_hamiltonian_encoding`](ex3-7_hamiltonian_encoding.ipynb) | Hamiltonian encoding | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-7_hamiltonian_encoding.ipynb) |
| 3.8 | [`ex3-8_intractable_search`](ex3-8_intractable_search.ipynb) | An intractable problem: cracking a safe | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-8_intractable_search.ipynb) |
| 3.9 | [`ex3-9_grover_search`](ex3-9_grover_search.ipynb) | Grover search on two qubits | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-9_grover_search.ipynb) |
| 3.10 | [`ex3-10_matrix_inversion`](ex3-10_matrix_inversion.ipynb) | Quantum matrix inversion (HHL) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-10_matrix_inversion.ipynb) |
| 3.11 | [`ex3-11_energy_estimation`](ex3-11_energy_estimation.ipynb) | Estimating an energy expectation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-11_energy_estimation.ipynb) |
| 3.12 | [`ex3-12_qaoa_hamiltonian`](ex3-12_qaoa_hamiltonian.ipynb) | The QAOA cost Hamiltonian | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex3-12_qaoa_hamiltonian.ipynb) |
| 4.1 | [`ex4-1_state_preparation`](ex4-1_state_preparation.ipynb) | State preparation (Möttönen et al.) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex4-1_state_preparation.ipynb) |
| 5.1 | [`ex5-1_quine_mccluskey`](ex5-1_quine_mccluskey.ipynb) | Quine–McCluskey Boolean compression | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex5-1_quine_mccluskey.ipynb) |
| 5.2 | [`ex5-2_single_qubit_gate`](ex5-2_single_qubit_gate.ipynb) | A single-qubit gate as a neural-network layer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex5-2_single_qubit_gate.ipynb) |
| 5.3 | [`ex5-3_controlled_gate`](ex5-3_controlled_gate.ipynb) | A controlled gate as a neural-network layer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex5-3_controlled_gate.ipynb) |
| 7.1 | [`ex7-1_grover_sparse_superposition`](ex7-1_grover_sparse_superposition.ipynb) | Grover search on a sparse data superposition | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex7-1_grover_sparse_superposition.ipynb) |
| 7.2 | [`ex7-2_ventura_martinez`](ex7-2_ventura_martinez.ipynb) | Ventura–Martinez Grover search | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex7-2_ventura_martinez.ipynb) |
| 7.3 | [`ex7-3_bayesian_net`](ex7-3_bayesian_net.ipynb) | Preparing a Bayesian-net quantum model | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ssuai/qml_examples/blob/main/ex7-3_bayesian_net.ipynb) |

## 3. Notebook layout

The notebooks are written in English and mostly follow this order:

1. **Title and learning goals:** which section of the book the example belongs to and what you will see.
2. **Setup:** imports, the version and target of the package in use (nudaq or cudaq), and fixed random seeds.
3. **The book's setup and key equations:** the example in plain words and the equations it uses.
4. **numpy reference:** reproduces the book's numbers with numpy.
5. **CUDA-Q implementation:** builds the circuit as an `@cudaq.kernel` and draws it with `cudaq.draw`. Results then come from `get_state`, `sample` or `observe`, as needed.
6. **Checks:** `assert`s that the CUDA-Q results match the book and the numpy reference.
7. **Visualisations:** each notebook has at least three figures, for example:
   - amplitude and probability bar charts before and after an operation
   - Bloch spheres
   - matrix heatmaps
   - parameter sweeps
   - decision boundaries
   - sampling histograms
8. **Explore:** cells for changing parameters, shot counts and inputs.
9. **Key takeaways:** a short summary.

**Conceptual or purely classical examples:** this covers image recognition, board games, cracking a safe and Quine–McCluskey. These notebooks first show the classical idea with numpy. They then add a small CUDA-Q example that connects to the book's quantum methods, and say in Markdown that this part goes beyond the book.

**Book errata:** the notebooks use the corrected values listed in `chapters/ERRATA.md` of the course-material repository. Where they differ from the printed book, a short note says so.

## 4. Qubit order (important)

| Object | Order |
|---|---|
| The book | $\|q_0 q_1 \dots q_{n-1}\rangle$, $q_0$ is the most significant bit |
| `cudaq.sample` bitstrings, `state.amplitude("01")` | same as the book: qubit 0 is left-most |
| `np.array(cudaq.get_state(...))` | **little-endian**: index $=\sum_q b_q 2^q$, qubit 0 is the least significant bit |
| Input to `cudaq.qvector(amplitudes)` | little-endian |
| Matrix for `cudaq.register_operation` | the first target qubit is the most significant bit |

Notebooks that show state vectors in the book's order include this function:

```python
def textbook_state(kernel, *args):
    v = np.array(cudaq.get_state(kernel, *args))      # CUDA-Q order: qubit 0 = least significant bit
    n = int(round(np.log2(v.size)))
    return v.reshape([2] * n).transpose(list(range(n))[::-1]).reshape(-1)
```

## 5. Rules for writing CUDA-Q kernels

Follow these when you change a notebook or add an example. A CUDA-Q kernel is not ordinary Python but a compiled subset of it.

- **Arguments:** annotate the type of every argument (`int`, `float`, `list[float]`, `cudaq.qview`, …).
  - Pass a list made with `arr.tolist()`, not a numpy array.
  - Default argument values are not allowed.
- **Globals:** do not use global variables inside a kernel; pass every value as an argument.
- **Not allowed inside a kernel:**
  - list comprehensions, strings, `print`, bitwise operations
  - `np.array`
  - numpy functions other than scalar math functions (`sin`, `cos`, `sqrt`, `exp`, `log`, …)
- **Measurement:** use `mz` only as the last operation of a kernel. Do not branch on measurement results and do not use `reset`. Kernels passed to `get_state` or `observe` contain no measurement.
- **Names:** do not give notebook-level names the same name as a gate (`x y z h s t rx ry rz r1 u3 swap mz cx …`). For example, write `X_train` or `xs` instead of `x = ...`.
- **APIs not used:**
  - `get_unitary`, `exp_pauli`, `set_target`
  - `make_kernel` (the builder API)
  - `cudaq.vqe`, `cudaq.run`, `cudaq.optimizers`

## 6. Tests

```bash
pip install -r requirements-dev.txt          # runs on nudaq, no CUDA-Q needed
python -m pytest                             # everything (about 4 minutes)
python -m pytest -m "not execute"            # static checks only (seconds)
QML_CUDAQ=real python -m pytest              # run the notebooks on an installed CUDA-Q (USE_CUDAQ=1)
```

After changing a notebook, refresh its stored outputs with `python tools/execute_notebooks.py` (runs on nudaq, about 4 minutes).

What `tests/test_notebooks.py` does (GitHub Actions runs the same tests on nudaq for every push):
- Every book example has exactly one notebook.
- File name, title, Colab badge, the `USE_CUDAQ` switch and `import nudaq as cudaq`, figure links, stored outputs that come from one run without errors, no APIs that are not used, no notebook-level names equal to gate names, the number of figures and a Key takeaways section.
- Each notebook runs top to bottom. By default it runs on [nudaq](https://github.com/ssuai/nudaq); with `QML_CUDAQ=real` it uses the installed CUDA-Q. Passing on nudaq does not guarantee that a notebook works on the real CUDA-Q.

## 7. License

The notebooks and the test code are under the [MIT License](LICENSE). The images in `figures/` are figures from the book *Machine Learning with Quantum Computers* (Springer) or redrawings of them, and are not covered by the MIT License.
