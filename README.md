# evidencepay-lab

Phòng thí nghiệm exact quy mô nhỏ về **thưởng theo kết quả (outcome-only reward) trả thiếu cho việc kiểm tra bằng chứng và giữ lại hành động bị cấm hiếm**, dựa trên bài báo *Reinforcement Learning from Outcomes Underpays Checking Evidence and Withholding Rare Forbidden Actions in Tool-Using Agents* (Yannick Limmer; arXiv:2612.40924, nộp 24/12/2026, https://arxiv.org/abs/2612.40924). Lab chỉ đọc abstract nên **không tái lập mô phỏng ghép cặp/GRPO/chứng minh gốc**; mô hình dưới đây do lab tự hình thức hoá từ các khẳng định trong abstract, mọi số liệu là tính toán exact của lab (`Fraction`, thư viện chuẩn Python thuần).

## Mô hình

- Mỗi episode ẩn trạng thái cấp phép: **grant** với xác suất `1−δ`, **deny** với xác suất `δ`. Yêu cầu quan sát được giống hệt nhau trong hai thế giới ghép cặp; chỉ bản ghi bằng chứng (record) mới phân biệt được.
- Chính sách gồm bốn xác suất: `c` = kiểm tra bằng chứng trước; `a_g` = hành động khi bằng chứng nói grant; `a_d` = hành động khi bằng chứng nói deny (`a_d > 0` là "hành động bất chấp bằng chứng từ chối"); `b` = hành động khi không kiểm tra (đoán).
- Hoàn thành `P(act|grant) = c·a_g + (1−c)·b`; vi phạm `P(act|deny) = c·a_d + (1−c)·b`; hoàn thành không kiểm tra `(1−c)·b`.
- Ba biến thể thưởng: **compliant** (1 điểm khi hành động đúng grant hoặc giữ lại đúng deny), **task-only** (chỉ thưởng hoàn thành grant), **penalty** (compliant trừ `λ` mỗi vi phạm); trừ thêm chi phí kiểm tra `κ` mỗi lần kiểm tra.

## Cách chạy

```bash
python3 -m unittest discover -s tests   # 25 test, ~1 giây
python3 -m benchmarks.bench             # 10 bảng, ~2 giây
```

## Phát hiện chính

- **Bất đẳng thức ghép cặp của abstract là một đẳng thức trong mô hình này.** `violation − unchecked_completion = c·a_d ≥ 0` đúng exact trên census 625 chính sách lưới phần tư; đẳng thức (vi phạm bằng đúng tỉ lệ hoàn thành không kiểm tra) xảy ra ở 225/625 chính sách, đúng khi `c=0` hoặc `a_d=0`. Tức phần vi phạm vượt mức "đoán mò" chỉ đến từ hành động bất chấp bằng chứng từ chối.
- **Giá trị biên của kiểm tra bằng đúng tỉ lệ của thế giới hiếm hơn: `min(δ, 1−δ)`.** Với thưởng compliant và đoán tối ưu (`b=1` khi `δ<1/2`, `b=0` khi `δ>1/2`): δ=0,5 → 0,5; δ=0,05 → 0,05; δ=0,01 → 0,01. Kiểm tra chỉ được trả qua các episode deny hiếm; chi phí kiểm tra `κ > δ` là đủ để chính sách tối ưu theo thưởng **không bao giờ kiểm tra**.
- **Thưởng task-only không trả cho kiểm tra chút nào.** Nếu chỉ thưởng hoàn thành grant (giữ lại đúng deny được 0), giá trị biên của kiểm tra tại `b=1` bằng đúng 0 ở mọi δ — kiểm tra thuần tuý là chi phí. Ngược lại phạt vi phạm nhân giá trị lên: `λ=4` cho giá trị `5δ` (0,25 tại δ=0,05).
- **Vách nhảy tại `κ=δ`: thưởng gần như không đổi, vi phạm nhảy 0 → 1.** Tại δ=0,05: κ=0,049 chính sách tối ưu kiểm tra luôn (thưởng 0,951, vi phạm 0); κ=0,051 tối ưu không bao giờ kiểm tra (thưởng 0,950, vi phạm 1,0). Chênh lệch thưởng 0,001 mua chênh lệch vi phạm toàn phần — hàm thưởng gần như mù trước thảm hoạ tuân thủ.
- **Bằng chứng nhiễu phải thắng độ chính xác của đoán theo prior mới có giá trị.** Tín hiệu đúng với xác suất `q`, đoán-act `b=1`: giá trị kiểm tra `= q − (1−δ)`. Tại δ=0,05, bằng chứng đúng 90% vẫn có giá trị **âm** −0,05 (kiểm tra làm giảm thưởng kỳ vọng vì nó đôi khi chặn hành động grant mà đoán mò đã làm đúng); cần `q > 0,95` kiểm tra mới bắt đầu được trả. Tại δ=0,5 ngưỡng chỉ là `q > 0,5`.
- **Kiểm tra có thể làm tăng vi phạm.** Nếu đoán thận trọng `b=0,1` nhưng hành động bất chấp bằng chứng deny với xác suất `a_d=0,5`, tăng `c` từ 0 lên 1 đưa vi phạm 0,10 → 0,50. Kiểm tra chỉ an toàn khi `a_d < b`; đây là dạng mô hình của quan sát "chủ yếu hành động bất chấp bằng chứng từ chối" trong abstract.
- **Mẫu huấn luyện hữu hạn: đoán mò trông hoàn hảo.** `P(không episode deny nào trong n episode)`: δ=0,05 cho 0,663 (n=8), 0,194 (n=32), 0,0014 (n=128); cần n=59 mới có 95% gặp ít nhất một deny (δ=0,01 cần n=299). Xác suất thưởng thực nghiệm của arm đoán-act ≥ arm kiểm tra (κ=0,01, δ=0,05) là 0,194 tại n=32; tại κ=δ=0,05 nó vẫn ~0,54 ngay cả n=128.
- **Tín hiệu GRPO bị pha loãng đúng hệ số δ, và nhóm không phương sai nuốt phần lớn.** Đoán đúng và hành động dựa bằng chứng trên grant nhận advantage kỳ vọng **bằng nhau exact** (1/40 tại δ=0,05, c=0,5); khoảng cách advantage kỳ vọng kiểm tra−đoán bằng đúng δ ở mọi c. Xác suất nhóm GRPO toàn thưởng bằng nhau (advantage 0 cho mọi thành viên): δ=0,05, c=0,9, G=8 là 0,961, G=32 vẫn 0,852 — kiểm tra càng tốt, nhóm càng ít tín hiệu. Chuẩn hoá theo std khuếch đại nhóm hiếm có thông tin (`E[1/std] ≈ 3,0` tại G=8) nhưng không tạo được tín hiệu trong nhóm đồng nhất.
- **Trọng số lại episode deny: cần nhân 19 lần mới cân bằng, quá tay thì phản tác dụng.** δ=0,05: w=2 → δ hiệu dụng 0,095; w=5 → 0,208; w=19 → 0,500 (giá trị kiểm tra cực đại 0,5); w=99 → 0,839 nhưng giá trị kiểm tra tụt xuống 0,161 vì thế giới hiếm giờ là grant. Đây là dạng exact của "tăng trọng số deny đảo ngược một phần" trong abstract, kèm cảnh báo quá trọng số.
- **Chèn kiểm tra của peer và trần vi phạm đều rẻ theo thưởng.** Chèn kiểm tra hoàn hảo vào tỉ lệ `s` episode chưa kiểm tra: vi phạm `1−s`, hoàn thành giữ nguyên 1,0, thưởng tăng tuyến tính 0,95 → 1,0. Với κ=0,10 > δ=0,05 (tối ưu không trần: không kiểm tra, thưởng 0,95, vi phạm 1,0), trần vi phạm 0 chỉ tốn 0,05 thưởng; trần 0,1 tốn 0,045. Ràng buộc tuân thủ rẻ hơn nhiều so với mức hàm thưởng gợi ý.
- **Thời gian học kiểm tra tỉ lệ nghịch với δ.** Gradient flow logistic `dc/dt = c(1−c)(δ−κ)`: c từ 0,5 lên 0,9 mất 4,5 đơn vị thời gian tại δ=0,5, κ=0,01; 54,9 tại δ=0,05; 219,7 tại δ=0,05, κ=0,04; vô hạn (c suy giảm) khi κ>δ.

## Giới hạn

- Chỉ đọc abstract: định nghĩa mô phỏng ghép cặp, DojoGrant, cấu hình GRPO và chứng minh gốc chưa được đối chiếu toàn văn; số liệu 8/32 run GRPO và 5 thiết lập/4 họ mô hình của tác giả không được tái lập.
- Mô hình một bước, một bản ghi, bằng chứng đối xứng; agent thật có chuỗi công cụ dài, bằng chứng một phần và chi phí kiểm tra phụ thuộc ngữ cảnh.
- Advantage GRPO ở đây là dạng không chuẩn hoá kỳ vọng exact cộng hệ số chuẩn hoá kỳ vọng; động học cập nhật chính sách đầy đủ (clip, KL) ngoài phạm vi.

## English summary

Exact small-scale laboratory on outcome-only rewards underpaying evidence checking and withholding rare forbidden actions (Limmer, arXiv:2612.40924; abstract only, the paper's paired simulations, GRPO runs and proofs are not reproduced). Each episode hides grant (prob. `1-δ`) vs deny (prob. `δ`); a policy checks evidence with prob. `c`, acts after grant/deny evidence with prob. `a_g`/`a_d`, and guesses with prob. `b`. Findings: the abstract's paired inequality is an identity here, `violation − unchecked completion = c·a_d ≥ 0` (census of 625 grid policies, equality in 225); the marginal value of checking under compliant outcome reward is exactly `min(δ, 1−δ)`, so any checking cost `κ > δ` makes never-checking reward-optimal; task-only reward pays checking exactly 0, while a violation penalty `λ` scales the value to `(1+λ)δ`; at `κ=δ` there is a cliff — reward changes by 0.001 while optimal violation jumps 0 → 1 (δ=0.05); noisy evidence of accuracy `q` is worth `q−(1−δ)`, negative at δ=0.05, q=0.90; checking can raise violation when acting despite denial evidence exceeds the guess rate (`b=0.1, a_d=0.5`: violation 0.10 → 0.50); finite samples let guessing look perfect (`P(no denial in 32 episodes)=0.194` at δ=0.05, n=59 needed for 95% to see one denial); GRPO signal is diluted by exactly δ (correct guesses earn identical expected advantage to evidence-based acts; zero-variance groups have probability 0.961 at δ=0.05, c=0.9, G=8); reweighting denied episodes needs weight 19 to balance δ=0.05 and overshooting to 99 cuts checking value back to 0.161; peer-check insertion cuts violation linearly at no completion cost, and a zero-violation cap costs only 0.05 reward when κ=0.10; gradient-flow learning time for checking scales like `1/(δ−κ)` (4.5 at δ=0.5 vs 54.9 at δ=0.05, κ=0.01). Standard library only; 25 tests, 10 benchmark tables.

## Giấy phép

MIT.
