# 거점 간 이동과 복귀 물량

**광주에서 나가는 화물을 먼저 찾아야 한다.** 더 구할 복귀 물량 785팔레트 가운데 550팔레트(70.1%)가 광주발이고, 그중 광주→서울이 315팔레트다. 물량이 가장 많은 서울–부산은 두 방향이 620과 585로 비슷해 35팔레트만 더 구하면 된다.

모두 만든 자료이며 실제 회사나 거점의 기록이 아니다.

## 실행

프로젝트 폴더의 PowerShell에서 실행한다. 모델은 호출하지 않는다.

```powershell
.venv/Scripts/python.exe -m slideengine quick --question (Get-Content -Encoding utf8 examples/chart_choices/flows/question.txt -Raw).Trim() --data examples/chart_choices/flows/data.csv --inputs examples/chart_choices/flows/inputs.yaml --out examples/out/chart_choices/flows --lang ko --llm none --question-spec examples/chart_choices/flows/question_spec.yaml
```

차트는 지정하지 않았다. 고른 이유는 출력 폴더의 `record/decisions.md`에 남는다.

## 자료

한 행은 한 달 동안 한 방향으로 옮긴 팔레트다. 거점 다섯 곳, 구간 10개, 방향 20개다.

| 열 | 뜻 |
|---|---|
| `lane` | 구간과, 두 방향 중 물량이 적은 출발지 |
| `origin`, `destination` | 출발 거점, 도착 거점 |
| `pallets` | 그 방향으로 옮긴 팔레트 |
| `loads_to_find` | 반대 방향 물량에서 이 방향 물량을 뺀 값. 0보다 작으면 0 |

## 한계

- 한 달 합계라서 요일별 차이나 추세는 알 수 없다.
- 오간 차가 같은 종류이고 같은 구간으로 돌아온다고 보았다. 운임, 거리, 차량 대수는 자료에 없다.
