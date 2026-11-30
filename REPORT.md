# REPORT - NumPy 신경망으로 손글씨 숫자 인식

코드를 길게 복사하지 말고, 구현할 때 판단한 내용과 검증 근거를 작성하세요.

<!-- [초안 상태] 2026-11-30 기준. 구현·테스트·MNIST baseline 1회 실행 완료. 남은 [TODO]: 0절 팀 정보, 6절 AI 사용 기록 일부, 7절 회고 -->

## 0. 팀 정보

| 반 | 팀명 | 팀원 | 구현·리뷰 방식 |
| --- | --- | --- | --- |
| [TODO] | [TODO] | [TODO] | 핵심 함수는 각자 구현 → 코어타임 리뷰 → 테스트 통과분만 main 병합 |

## 1. 전체 학습 흐름

MNIST baseline 실행 기준 (B = 128, H = 128). 60,000장을 128장씩 자르므로 epoch마다 469번 반복하고, 마지막 batch만 96장이다.

```text
x_batch                       (128, 784)
-> Affine 1                   (128, 128)
-> ReLU                       (128, 128)
-> Affine 2 / logits          (128, 10)
-> SoftmaxWithLoss            scalar

loss
-> dlogits                    (128, 10)
-> Affine 2 backward          dW2 (128, 10) / db2 (10,) / dx (128, 128)
-> ReLU backward              (128, 128)
-> Affine 1 backward          dW1 (784, 128) / db1 (128,) / dx (128, 784)
-> optimizer update
```

**순서가 이래야 하는 이유**

- **Forward → Loss:** loss는 logits가 있어야 계산할 수 있다.
- **Loss → Backward:** backward의 출발점인 `dlogits = (p − onehot) / B`는 loss를 계산할 때 저장한 확률 p와 정답이 있어야 만들 수 있다.
- **Backward는 Forward 직후:** 각 층은 forward 때 저장한 값(Affine의 x, ReLU의 mask)으로 gradient를 계산한다. 사이에 다른 batch로 forward를 하면 저장값이 덮어써져서 엉뚱한 gradient가 나온다.
- **Update는 Backward 다음:** gradient가 다 채워진 뒤에 W와 b를 바꾼다. backward 중간에 W를 바꾸면, 아래층으로 보내는 `dx = dout @ W.T`가 forward 때와 다른 W로 계산된다.
- **Affine 1의 dx:** (128, 784)로 계산은 되지만 입력 픽셀은 학습 대상이 아니라서 쓰이지 않는다.

## 2. 핵심 구현

### 2.1 Affine

- **`x @ W + b`의 shape:** x (B, in) @ W (in, out) = (B, out). 여기에 b (out,)가 broadcasting으로 B개 행에 똑같이 더해진다. W의 열 하나가 뉴런 하나의 가중치다.
- **`dW = x.T @ dout`이 되는 이유:**
  - 가중치 `W[i, j]`를 조금 바꾸면 출력은 그 가중치에 곱해졌던 입력 `x[n, i]`배만큼 변한다. 그래서 가중치 하나의 gradient는 `dout[n, j] × x[n, i]`다.
  - 같은 W를 batch의 모든 그림이 공유하므로, 그림 n 전체에 대해 합산한다.
  - 행렬곱은 가운데 축을 합산하므로, x를 전치해 그림 축(B)을 가운데에 두면 `(in, B) @ (B, out)`이 이 합산을 한 번에 한다.
- **`db`를 batch 방향으로 합산하는 이유:** forward에서 b가 모든 그림에 똑같이 더해졌다(복사). 따라서 b를 바꾸면 모든 그림의 출력이 같이 변하고, loss 변화는 그림별 변화의 합이다. 그래서 `dout.sum(axis=0)`이다.
- **forward 입력을 저장해야 하는 이유:** backward는 dout만 인자로 받는다. 그런데 dW를 계산하려면 forward 때의 입력 x가 필요하다. 함수가 끝나면 지역변수는 사라지므로 `self.x`에 저장해 둔다. Affine 1은 픽셀을, Affine 2는 ReLU 출력을 각자 저장한다.

### 2.2 ReLU

- **forward에서 저장한 mask:** `x <= 0`인 칸이 True인 bool 배열이다. x와 shape가 같다. "forward에서 0으로 지운 칸"의 기록이다.
- **backward에서 gradient가 0이 되는 위치와 이유:**
  - mask가 True인 칸, 즉 forward 때 입력이 0 이하였던 칸이다.
  - 그 칸은 입력을 조금 바꿔도 출력이 0으로 고정돼 loss가 변하지 않으므로 gradient가 0이다.
  - 켜졌던 칸은 출력 = 입력이라 기울기가 1이고, dout이 그대로 통과한다.
  - 같은 입력에서 계속 꺼진 뉴런은 gradient가 계속 0이라 가중치가 고쳐지지 않는다. 이것이 죽은 ReLU다.

### 2.3 SoftmaxWithLoss

- **logits와 확률의 차이:** logits는 마지막 Affine이 낸 점수로, 범위 제한이 없다. 확률은 Softmax를 거친 값으로, 0~1이고 행 합이 1이다. Softmax는 순서를 바꾸지 않으므로 예측(argmax)은 logits만으로 할 수 있다.
- **max-shift를 적용한 이유:** float64에서 exp(710) 근처부터 inf가 되어 inf/inf = nan이 나온다. `exp(z − c) = exp(z) / exp(c)`라 분자와 분모의 exp(c)가 약분되므로, 행 최댓값을 빼도 확률은 같고 overflow만 막는다.
- **모든 logits가 같을 때 loss가 `ln(10)`인 이유:** 확률이 전부 1/10이 되어 −ln(1/10) = ln 10 ≈ 2.3026이다. 학습 전 모델의 기준점으로 쓴다.
- **gradient가 `(확률 − 정답 one-hot) / batch_size`가 되는 의미:**
  - 정답 칸은 p − 1 < 0이고, update에서 부호가 뒤집히므로 그 점수를 올린다.
  - 오답 칸은 +p이므로 내린다. 가장 헷갈리게 한 오답(p가 큰 칸)일수록 더 세게 내린다.
  - `/ batch_size`는 loss를 batch 평균으로 정의했기 때문이다.
  - 구현 후 확인: MNIST 128장에서 dlogits (128, 10)의 행 합 절댓값이 최대 2.6e-18로 사실상 0이다. 한 행에서 확률 합도 1이고 one-hot 합도 1이라서 빼면 0이 된다. 즉 정답 점수를 올리는 양과 오답 점수들을 내리는 양이 항상 같다.

### 2.4 SGD와 학습 루프

- **gradient 반대 방향으로 이동하는 이유:** gradient는 loss가 커지는 방향이다. `W ← W − lr × dW`로 반대 방향으로 한 걸음 가면 loss가 줄어든다.
- **파라미터를 제자리에서 갱신해야 하는 이유:**
  - Affine 레이어의 `self.W`와 `model.params["W1"]`은 같은 배열 객체를 가리키는 두 참조다.
  - `params[key] = params[key] − lr × grad`처럼 쓰면 새 배열이 만들어지고, dict만 새 배열을 가리킨다. 레이어는 옛 배열을 계속 쓰므로 학습이 되지 않는다.
  - `-=`는 같은 배열의 내용을 바꾸므로 양쪽 모두에 반영된다.
- **한 미니배치에서 실행한 네 단계:**
  1. Forward: `model.forward(x_batch, train=True)`. (B, 784) 그림이 logits (B, 10)이 된다. 이때 각 층이 x와 mask를 저장한다.
  2. Loss: `criterion.forward(logits, y_batch)`. scalar loss를 계산하고, backward에 쓸 확률 p를 저장한다.
  3. Backward: `criterion.backward()`로 dlogits (B, 10)를 만들어 `model.backward()`에 넘긴다. 층을 역순으로 지나며 `model.grads`에 W1·b1·W2·b2의 gradient가 채워진다.
  4. Update: `optimizer.update(model.params, model.grads)`. `params[key] -= lr * grads[key]`로 제자리에서 갱신하므로 레이어가 쓰는 W도 같이 바뀐다.

## 3. 검증 결과

| 검증 | 실행 조건 | 결과 | 무엇을 확인했는가 |
| --- | --- | --- | --- |
| 작은 배열 단위 테스트 | 각 함수 | Affine 8/8, ReLU 5/5, SoftmaxWithLoss 11/11, SGD 4/4 통과 | 값과 shape |
| 초기 loss | 학습 전 모델, MNIST 128장 | 2.4359 (`ln(10)` = 2.3026, 정상 범위 2.0~2.8 안) | 출력층 forward |
| gradient check | hidden 16, 8장, 파라미터별 6곳, 허용 1e-6 | 통과. 최대 상대 오차 0.00e+00 | backward 수학적 일치 |
| 학습 Smoke | 인공 데이터 1,000장, Adam lr 0.001, 5 epoch | loss 1.650 -> 0.007, 파라미터 4개 모두 변함 | 네 단계 연결과 parameter 변화 |
| 전체 테스트 | `pytest tests/ -v` | 36/36 통과 (gradient check 2, Smoke 6 포함) | 전체 불변조건 |

gradient check 오차 0.00e+00은 차이가 정확히 0이라는 뜻이 아니다. 두 gradient 차이가 `atol` 1e-8 이하면 상대 오차를 0으로 기록하는 제공 코드 규칙 때문에, 검사한 모든 위치의 차이가 1e-8 이하였다는 의미다.

인공 데이터 정확도 검사는 학습 연결을 확인하는 테스트일 뿐 MNIST 성능 목표가 아닙니다.

## 4. MNIST 실행 관찰

| 항목 | 값 |
| --- | --- |
| hidden size | 128 |
| optimizer / learning rate | SGD / 0.1 |
| epochs / batch size | 10 / 128 |
| 파라미터 수 | 101,770 (W1 100,352 + b1 128 + W2 1,280 + b2 10) |
| 첫 epoch loss | 0.4561 |
| 마지막 epoch loss | 0.0903 (10 epoch 동안 매번 감소) |
| 관찰한 정확도 | 테스트 97.05% (학습 전 9.87%), 학습 데이터 97.72% |
| 실행 시간 | 211.2초, epoch당 약 21초 (로컬 CPU) |

정확도는 실행 상태를 관찰하기 위한 값이며 제출 통과 기준이 아닙니다. 학습 전후 예측이 어떻게 달라졌는지 한두 문장으로 적으세요.

```text
정답    : 7 2 1 0 4 1 4 9 5 9
학습 전 : 3 2 2 3 2 2 2 2 1 0
학습 후 : 7 2 1 0 4 1 4 9 6 9
```

학습 전에는 무작위 초기 가중치 때문에 대부분 2로 예측했고, 정확도 9.87%는 10개 중 하나를 찍는 수준이다. 학습 후에는 테스트 앞 10장 중 9장을 맞혔고, 5를 6으로 틀렸다. loss는 1→2 epoch에서 가장 크게 줄고 뒤로 갈수록 덜 준다. 맞히는 그림이 늘수록 `p − onehot`이 작아져 gradient도 작아지기 때문이다. 학습 데이터와 테스트 정확도 차이가 0.7%p라 과적합은 거의 없다.

## 5. 오류와 해결 과정

| 증상 | 처음 세운 가설 | 확인한 최소 입력 | 실제 원인 | 수정 후 검증 |
| --- | --- | --- | --- | --- |
| Affine forward 테스트 4개 실패, `AttributeError: 'Affine' object has no attribute 'w'` | 식이 틀림 | `test_affine.py -k Forward` | `self.W`를 `self.w`로 씀. Python은 대소문자를 구분한다 | 4/4 통과 |
| Affine backward의 dW 검사 실패. 에러 없이 dW가 전부 0 | dW 식이 틀림 | `test_affine.py -k Backward`, `[0,0]: 0.0 (ACTUAL), 7.0 (DESIRED)` | `self.dw`(소문자)에 대입함. Python은 새 필드를 조용히 만들고, 진짜 `self.dW`는 초기값 0으로 남음 | 8/8 통과 |
| ReLU backward `TypeError: 'builtin_function_or_method' object does not support item assignment` | mask 인덱싱 문제 | `test_relu.py` | `dout.copy`에 괄호가 빠져 복사본이 아니라 copy 함수 자체가 대입됨 | 5/5 통과 |

## 6. 참고와 AI 사용 기록

| 출처 | 질문·참고 내용 | 내가 먼저 시도한 것 | 직접 검증한 방법 |
| --- | --- | --- | --- |
| AI (Claude) | 신경망 전체 구조, forward·backward 개념, Affine backward 식의 유도(숫자 예시, for문과 행렬곱 비교) | Affine forward·backward는 설명을 듣고 직접 작성 | 단위 테스트, for문 버전과 `x.T @ dout` 결과 비교 |
| AI (Claude) | ReLU forward·backward 코드를 AI가 제시 | mask 개념을 먼저 학습한 뒤 코드를 받아 입력 | `test_relu.py` 5/5, 2×2 배열로 mask 동작 확인 |
| [TODO] | | | |

## 7. 회고

- 이제 코드와 shape으로 설명할 수 있는 개념: [TODO]
- 아직 설명하기 어려운 개념: [TODO]
- 다시 구현한다면 먼저 확인할 것: [TODO]
