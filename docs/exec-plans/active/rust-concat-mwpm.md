# SDQC 포크 분리와 concatenated MWPM 디코더의 Rust 최적화

SDQC 연구에 특화된 회로와 노이즈 모델은 개인 계정의 **공개 독립 저장소 `seokhyung-lee/color-code-stim-sdqc`**에서 관리한다. 이 문서에서는 이 저장소를 SDQC 포크라고 부른다. 누구나 기존 이력과 이후 푸시한 변경을 볼 수 있다.

**원본 `main`을 SDQC 포크에 두 번 병합한다.** 첫 번째는 Python 오류 수정 후, 두 번째는 Rust 최적화 후다. 원본 `main`에 SDQC 전용 변경을 넣지 않고, 포크의 기존 커밋은 리베이스하지 않는다.

## 저장소별 작업 순서

1. **SDQC 포크를 먼저 분리한다.** `seokhyung-lee/color-code-stim-sdqc`에 [원본의 sdqc 브랜치](https://github.com/seokhyung-lee/color-code-stim/tree/a43f42f8cfb76ce0a723559f5946bbeca35f5ed4) 이력과 연구용 노트북을 그대로 보존한다.
2. **원본에서 Python 오류 두 건을 수정한다.** `main`에서 시작한 현재 작업 브랜치 `perf/rust-concat-mwpm-decoder`에서 BP의 오류 매핑과 erasure 부분 보정을 고친다. 검증과 시간 측정을 마친 Python 수정본을 원본 `main`에 반영하고 커밋을 기록한다.
3. **1차 병합으로 SDQC에 Python 수정을 반영한다.** 포크에서 원본 `main`의 Python 수정본을 병합한다. 포크에서 회로를 검증하고 같은 샷으로 다시 비교할 수 있도록 Python 결과와 시간을 남긴다. 여기까지 마친 뒤 Rust 작업을 시작한다.
4. **원본에서 Rust 이전과 최적화를 진행한다.** 범용 회로에서 수정한 Python과 Rust를 대조한다. 검증과 성능 비교를 마친 최적화 버전을 원본 `main`에 반영하고 커밋을 기록한다.
5. **2차 병합으로 SDQC에 Rust 최적화를 반영한다.** 1차 병합 이력이 있는 포크에 원본 `main`의 최적화 버전을 병합한다. 1차 병합 때 확보한 SDQC 입력을 다시 사용해 결과와 속도를 비교한다.

![Python 수정 후 1차 병합과 Rust 최적화 후 2차 병합을 모두 원본 main에서 SDQC 포크 방향으로 진행한다.](./rust-concat-mwpm-merges.svg)

### 독립 저장소의 연결과 이력 보존

SDQC 작업용 로컬 저장소에서 `origin`은 `seokhyung-lee/color-code-stim-sdqc`, `upstream`은 [seokhyung-lee/color-code-stim](https://github.com/seokhyung-lee/color-code-stim)으로 설정한다. 두 차례 모두 해당 단계에서 검증한 원본 `main` 커밋을 가져와 SDQC 작업 브랜치에 병합한다. 기존 원본 작업 트리의 원격 설정은 변경하지 않는다.

2026년 12월 22일 확인한 [원본 main과 sdqc의 차이](https://github.com/seokhyung-lee/color-code-stim/compare/main...sdqc)에서 공통 조상은 `416e802`이고 `sdqc`에만 있는 커밋은 6개다. 원본 `main`은 `0eb3593`, `sdqc`는 `a43f42f`였다. 실행 직전 두 끝 커밋을 다시 확인하고 새로 추가된 작업을 보존한다.

초기 파일 없이 공개 저장소를 만들고 원본 `sdqc`의 끝 커밋을 그대로 가리키는 `sdqc` 브랜치를 푸시해 기본 브랜치로 사용하는 방안을 제안한다. 분리 직후 GitHub의 소유자, 공개 설정, 기본 브랜치, 원격 커밋과 트리, [SDQC 노트북](https://github.com/seokhyung-lee/color-code-stim/blob/a43f42f8cfb76ce0a723559f5946bbeca35f5ed4/notebooks/sdqc.ipynb)을 대조한다. 원본의 로컬 및 원격 `sdqc` 브랜치는 그대로 보존한다.

각 단계에서 검증한 변경만 해당 저장소에 커밋하고 푸시한다. 원본 `main`의 반영 결과와 SDQC 포크의 병합 결과를 각각 원격 커밋으로 확인한다. 패키지 배포와 릴리스 태그 생성은 이번 작업 범위에서 제외한다.

## 원본 저장소의 최적화 범위

- **Python 인터페이스를 유지한다.** [ColorCode.decode](../../../src/color_code_stim/color_code.py#L888), [ConcatMatchingDecoder.decode](../../../src/color_code_stim/decoders/concat_matching_decoder.py#L74), [BeliefConcatMatchingDecoder.decode](../../../src/color_code_stim/decoders/belief_concat_matching_decoder.py#L93)의 호출법과 NumPy 반환 형식을 보존한다.
- **기존 MWPM 솔버를 사용한다.** Rust에서 PyMatching의 C++ 코어를 직접 호출한다. 새 구현과 기존 Python 구현의 검증에 같은 최신 소스를 쓴다. 2026년 12월 22일 공식 기본 브랜치와 [v2.4.0](https://github.com/oscarhiggott/PyMatching/releases/tag/v2.4.0)이 모두 가리킨 [`6f63b2b9474ba0fa7e511fe52bffdce858a06984`](https://github.com/oscarhiggott/PyMatching/commit/6f63b2b9474ba0fa7e511fe52bffdce858a06984)을 이번 비교에 고정한다.
- **기본 복호와 comparative decoding을 옮긴다.** 두 단계의 매칭, 색과 논리 클래스 선택, 원래 오류 순서 복원, 논리 관측값과 logical gap 계산을 포함한다.
- **Erasure matcher를 옮긴다.** 세 색의 교집합 계산, 유효성 검사, 전처리 실패 샷의 재복호와 부분 보정, 결과 병합을 포함한다.
- **BP 연동을 옮긴다.** BP 출력으로 샷별 DEM을 재구성하고 확률과 매칭 가중치를 갱신한다. BP와 비교 복호, erasure matcher를 조합한 호출도 포함한다.
- **동점에서는 다른 유효한 보정을 허용한다.** 같은 샷에서 최소 가중치와 논리 예측이 같고 보정이 입력 syndrome을 재현하면 선택 색과 보정 배열은 달라도 된다. [동점 판정 기준](#동점일-때의-출력-호환성)에 따라 허용된 차이와 오류를 따로 보고한다.

## 수정 전 Python 성능

[재측정 기록과 검증 결과](./rust-concat-mwpm-baseline.md)에 입력, 환경, 원자료와 단회 측정 이력을 모았다. 아래는 Apple M5 Max에서 한 스레드로 실행한 Python 구현의 시간 중앙값이다. 객체 생성과 샘플링은 제외했다. 첫 호출은 [DEM 지연 초기화](../../../src/color_code_stim/color_code.py#L458)를 포함한다.

| 복호 | 배치 크기 | 반복 횟수 | 거리 3 첫 호출 | 거리 5 첫 호출 |
| --- | ---: | ---: | ---: | ---: |
| 기본 | 16,384 | 7 | 159.2 ms | 625.9 ms |
| 비교 | 16,384 | 7 | 351.3 ms | 1,557.0 ms |
| 비교 + erasure | 16,384 | 3 | 587.5 ms | 3,817.7 ms |
| 비교 + erasure + 부분 보정 | 16,384 | 3 | 634.4 ms | 3,969.0 ms |
| BP + 기본 | 64 | 3 | 657.4 ms | 2,228.4 ms |
| BP + 비교 | 64 | 3 | 741.9 ms | 2,465.8 ms |
| BP + 비교 + erasure | 64 | 3 | 735.8 ms | 2,488.2 ms |

동일 객체의 두 번째 호출은 기본 복호에서 거리 3과 5가 각각 84.5ms와 415.1ms, 비교 복호에서 277.8ms와 1,351.2ms였다. 각 단계별 시간 비중은 아직 측정하지 않았다.

## 1. Python 오류 수정과 기준 측정

**BP가 갱신한 열 순서와 보정의 불일치.** [샷별 정렬](../../../src/color_code_stim/decoders/belief_concat_matching_decoder.py#L269) 뒤 [초기 열 순서로 보정을 복원](../../../src/color_code_stim/decoders/concat_matching_decoder.py#L278)한다. BP + 기본과 BP + 비교에서 입력 syndrome을 재현한 보정은 각각 거리 3에서 64개 중 4개, 거리 5에서 64개 중 0개였다. 같은 매칭 결과를 샷별 순서에 맞춰 해석하면 네 조건에서 각각 64개 모두 일치했다. BP + 기본의 논리 예측도 거리 3에서 25개, 거리 5에서 26개 달라진다.

**Erasure 부분 보정의 배치 의존성.** [결과 병합](../../../src/color_code_stim/decoders/concat_matching_decoder.py#L366)이 전처리에 성공한 샷이 있을 때만 실행된다. 거리 5에서 첫 8샷만 주면 모두 전처리에 실패했다. 같은 샷을 첫 64샷에 포함했을 때와 비교해 논리 예측 2개와 보정 6개가 달랐다.

### 수정과 검증 순서

1. 두 사례를 수정 전 Python에서 재현한다. 물리 검출기의 syndrome과 보정이 예측하는 논리값을 [독립적으로 검사](./rust-concat-mwpm-baseline.md#보정-검증)한다. 비교 복호에서 추가한 클래스 열은 물리 검출기와 분리한다.
2. BP가 [샷별로 정렬한 2단계 DEM](../../../src/color_code_stim/stim_symbolic.py#L155)의 순열을 보정 복원까지 전달한다. 다른 샷과 공유하는 초기 매핑은 변경하지 않는다. 거리 3과 5의 첫 64샷에서 BP + 기본과 BP + 비교 모두 64개 보정이 입력을 재현하는지 확인하고, BP를 끈 경로의 결과도 대조한다.
3. Erasure 전처리에 실패한 샷은 같은 배치에 성공한 샷이 있는지와 관계없이 부분 보정을 정확히 한 번 합친다. 거리 5의 첫 8샷을 단독으로 복호하거나 64샷에 포함했을 때 보정과 논리 예측이 일치해야 한다. 전체 성공, 전체 실패, 혼합 배치와 `full_output`을 끈 경우도 검사한다.
4. **수정한 Python을 Rust 검증 기준으로 확정한다.** 기존 Python과 수정한 Python의 보정 및 논리 예측이 달라진 샷과 이유를 기록한다. 원본과 SDQC 포크에서 각각 수정된 Python의 시간을 측정한다. 속도 향상 배수는 같은 저장소와 회로에서 수정한 Python의 시간 중앙값을 Rust의 시간 중앙값으로 나눠 계산한다.

### SDQC 1차 병합과 Python 기준 측정

원본 `main`의 Python 수정 커밋을 포크의 SDQC 브랜치에 병합한다. 현재 두 브랜치를 읽기 전용으로 비교했을 때 `belief_concat_matching_decoder.py`에 충돌이 예상된다. `color_code.py`와 `bp_decoder.py`도 양쪽에서 바뀌었다. 원본에서 삭제하고 포크에서 수정한 `notebooks/sdqc.ipynb` 등 연구 자료와 SDQC 설정을 보존하고, 디코더는 원본의 수정된 초기화 방식과 오류 수정 사항을 반영한다.

분리 당시의 [SDQC 회로](https://github.com/seokhyung-lee/color-code-stim/blob/a43f42f8cfb76ce0a723559f5946bbeca35f5ed4/src/color_code_stim/circuit_builder.py#L651)와 1차 병합 결과를 대조한다. `sdqc_memory`에서 기본 분할이 없는 거리 5, 분할이 있는 거리 7과 모든 면을 분할하는 설정을 검증 사례로 제안한다. 셔틀링 위치와 네 가지 오류 확률, 검출기 순서, 논리 관측값의 정의를 확인한다.

포크에서 BP 및 부분 보정 검사를 다시 수행하고, 검증에 사용한 회로와 샷, 옵션, 논리 예측과 보정, 시간 및 커밋을 보존한다. 원본의 범용 회로와 포크의 SDQC 회로 결과는 별도로 관리한다.

## 2. Rust 백엔드와 솔버 연결

### Python에서 배치를 한 번 전달한다

예를 들어 `code.decode(det, full_output=True)` 호출 한 번에 검출기 행렬 전체를 전달한다. Python은 인자와 결과를 기존 API에 맞춘다. Rust는 디코더별 모델과 작업 버퍼를 소유하고 색, 논리 클래스, 샷을 순회한다. 실행 중 샷마다 Python으로 돌아오지 않는다. 외부에서 들어오는 회로와 DEM 데이터 준비 시간은 별도 기록하며, 초기화 비용을 첫 호출 밖으로 옮긴 경우 생성과 첫 호출의 합도 비교한다.

### 솔버 연결을 먼저 검증한다

[PyMatching 빌드 설정](https://github.com/oscarhiggott/PyMatching/blob/6f63b2b9474ba0fa7e511fe52bffdce858a06984/CMakeLists.txt#L118-L134)의 `libpymatching`과 같은 소스에서 지정한 Stim을 빌드한다. Rust와 C++ 사이의 작은 연결 계층에서 [기존 MWPM 객체를 사용하는 복호 함수](https://github.com/oscarhiggott/PyMatching/blob/6f63b2b9474ba0fa7e511fe52bffdce858a06984/src/pymatching/sparse_blossom/driver/mwpm_decoding.h#L51-L63)를 호출한다. [기존 배치 구현](https://github.com/oscarhiggott/PyMatching/blob/6f63b2b9474ba0fa7e511fe52bffdce858a06984/src/pymatching/sparse_blossom/driver/user_graph.pybind.cc#L233-L316)의 경계 처리, 평행 간선 선택, 오류 번호, 가중치 환산과 동점을 대조한다.

BP는 현재 쓰는 `ldpc` 2.3.8의 C++ 코어를 재사용하는 방안을 우선 검토한다. 이 경우 Rust가 [현재 샷별 Python 루프](../../../src/color_code_stim/decoders/bp_decoder.py#L152)와 후속 변환을 맡는다. BP 자체의 반복 규칙은 유지하고 LLR, 수렴 여부, 반복 설정과 스케줄별 결과를 비교한다. 두 C++ 라이브러리의 실제 링크와 배포 가능 여부는 구현 전에 작은 예제로 확인할 항목이다.

## 3. 경로별 Rust 이전과 최적화

기본 복호에서 한 색의 두 단계를 먼저 연결해 Python과 대조한 뒤 세 색과 비교 복호로 확장한다. 1단계 결과를 사용하는 erasure matcher와 샷별 가중치가 필요한 BP를 차례로 연결하고 두 전처리를 함께 켠 경우를 확인한다. 각 경로에서 결과를 검증한 뒤 그래프 구성, 매칭, 배열 변환에 걸리는 시간을 분리해 최적화 효과를 확인한다.

- **기본 복호.** [1단계](../../../src/color_code_stim/decoders/concat_matching_decoder.py#L481)와 [2단계](../../../src/color_code_stim/decoders/concat_matching_decoder.py#L535)의 그래프를 모델당 최대 6개 보관한다. 빈 체크를 제거할 행과 색별 검출기 위치를 미리 계산한다. [2단계 오류 매핑](../../../src/color_code_stim/dem_utils/dem_decomp.py#L93)을 인덱스로 표현하고 매 샷의 최저 가중치 후보만 보관한다. 모델과 가중치가 달라진 그래프를 재사용하지 않는다.
- **비교 복호.** 논리 클래스 사이에서 그래프를 공유하고 마지막 검출기 열만 바꾼다. 클래스가 동점이면 [기존 선택 규칙](../../../src/color_code_stim/utils.py#L114)에 따라 수정한 Python과 같은 논리값을 반환한다. 같은 클래스에서 동점인 색은 아래 기준에 따라 달라도 된다. logical gap은 클래스별 최소 가중치 중 가장 작은 두 값의 차이다. 논리값만 요청하면 원래 DEM의 전체 보정을 만들지 않는다. `logical_value`를 고정한 경우는 한 클래스만 검사한다.
- **Erasure 전처리.** [세 색의 오류 후보 교집합](../../../src/color_code_stim/decoders/concat_matching_decoder.py#L563)을 구하고 [밀집 행렬 곱](../../../src/color_code_stim/decoders/concat_matching_decoder.py#L639)을 희소 패리티 계산으로 대체한다. 실패한 샷만 모아 후속 복호하고 원래 샷 순서대로 합친다. 모두 성공하거나 모두 실패한 배치와 두 경우가 섞인 배치에서 부분 보정과 논리값 복원을 각각 확인한다.
- **BP 연동.** [샷별 확률 갱신](../../../src/color_code_stim/decoders/belief_concat_matching_decoder.py#L165)에서는 LLR 변환과 확률 범위 제한을 유지한다. 변하지 않는 오류의 연결 관계를 미리 준비하고 [샷별 확률 합성과 정렬](../../../src/color_code_stim/stim_symbolic.py#L155)만 다시 계산한다. 정렬에 따른 열 순열과 오류 번호를 함께 넘긴다. 가중치에 따라 평행 간선의 선택이 달라질 수 있으므로 고정 그래프와 캐시를 분리한다.

## 4. 검증과 성능 보고

1. [기존 테스트](../../../tests/test_circuit_generation_simulation.py) 외에 동일 입력에 대한 두 단계의 예측, 가중치, 선택 색, 보정, 논리값, logical gap, 전처리 성공 여부를 비교한다. 샷별 물리 syndrome과 논리 관측값을 독립적으로 다시 계산한다. 논리 오류율이 같아도 예측이 달라진 샷을 따로 집계한다.
2. 단일 샷과 배치, 색 선택과 순서, 복수 관측값, 고정 논리값, `full_output`, `check_validity`, cultivation 사후선별, BP와 erasure의 조합, [시뮬레이션](../../../src/color_code_stim/simulation/simulator.py#L177), [저장과 복원](../../../src/color_code_stim/color_code.py#L1146)을 검사한다. 배치를 나누거나 순서를 바꿔도 같은 샷의 논리 예측과 보정 유효성이 유지되는지 확인한다.
3. [현재 배포 절차](../../../.github/workflows/release.yml)에서 바뀌어야 할 네이티브 빌드를 검토하고, 별도 환경에서 wheel을 설치해 패키지와 회로 자산을 확인한다. 측정에는 최적화 빌드를 사용한다.
4. 동일 PyMatching 커밋, 장비, 스레드 수, 입력 해시, 모드, 배치 크기로 Python과 Rust의 순서를 번갈아 측정한다. 첫 호출, 같은 객체의 두 번째 호출, 생성과 첫 호출의 합을 구분한다. 경로별 중앙값, 범위, 속도 향상 배수, 일치하지 않은 출력과 원인을 보고한다. BP는 현재 64샷과 같은 조건으로 비교한다.

### 동점일 때의 출력 호환성

예를 들어 `colors=["b", "r"]`에서 같은 논리 클래스의 두 색이 공동 최저라면 Python은 먼저 지정한 파란색을 택한다. Rust가 빨간색을 고르거나 같은 색에서 다른 최소 가중치 보정을 골라도 아래 조건을 모두 만족하면 허용한다. 이때 [사용 예제](../../../getting_started.ipynb)의 `best_colors`나 `error_preds`가 달라질 수 있다.

- **최소 가중치가 같다.** 같은 입력과 가중치 규칙에서 두 후보가 실제로 같은 최솟값을 달성했는지 확인한다. 서로 다른 색의 점수는 그래프별 환산을 적용한 뒤 비교한다. 반환된 실수의 반올림 오차만으로 동점을 인정하지 않는다.
- **논리 예측이 같다.** 샷별로 수정한 Python의 논리값과 일치해야 한다. 서로 다른 논리 클래스가 동점이라서 logical gap이 0인 경우에도 적용한다. logical gap과 전처리 성공 여부도 대조한다.
- **보정이 유효하다.** 원래 DEM 순서로 복원한 보정 $e$가 물리 syndrome $s$와 반환한 논리값 $\hat{\ell}$을 모두 설명해야 한다. $H_{\mathrm{phys}}e=s\pmod 2$와 $Le=\hat{\ell}\pmod 2$를 독립적으로 검사한다. 비교 복호의 추가 클래스 열은 물리 검출기에서 제외한다.

동점으로 허용한 차이는 모드별 샷 수와 대표 사례를 남긴다. 동점이 확인되지 않은 보정 차이, 논리값 불일치, 유효하지 않은 보정은 검증 실패로 분류한다. 시간 측정과 별도로 `full_output=True`에서 보정을 검사하고 일반 호출과 논리 예측이 일치하는지도 확인한다.

## 5. SDQC 2차 병합과 최종 검증

- **이력과 병합 방향.** 두 병합 모두 포크에서 진행한다. 각 병합의 부모로 포크의 직전 커밋과 원본 `main`의 해당 단계 커밋이 남아야 한다. 2차 병합 결과에 1차 병합 이력과 그 이후의 포크 변경이 보존되고, 원본 `main`에는 SDQC 전용 변경이 유입되지 않았는지 확인한다.
- **회로와 복호 결과.** 1차 병합 때의 SDQC 회로와 노이즈 설정을 재확인한다. 같은 샷을 2차 병합 후 Rust에 입력해 [동점 판정 기준](#동점일-때의-출력-호환성)으로 대조하고, SDQC 회로에서도 실제로 Rust 백엔드가 사용됐는지 확인한다.
- **보고.** 원본과 포크별로 수정된 Python 대비 Rust 실행 시간과 속도 향상 배수, 오류 및 허용된 동점 차이를 보고한다. 포크에서는 두 병합 커밋과 충돌 해결 내역도 남긴다.

