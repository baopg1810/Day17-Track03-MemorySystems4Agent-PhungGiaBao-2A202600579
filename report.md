# Báo cáo Benchmark: Memory Systems for AI Agent

Lệnh đã chạy:

```bash
python src\benchmark.py
```

## 1. Standard Benchmark

Dataset: `data/conversations.json`

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 1770              | 16387                   | 0.04                 | 0.21             | 0                     | 0           |
| Advanced | 2172              | 27696                   | 0.78                 | 0.83             | 415                   | 0           |

### Phân tích Standard Benchmark

`Baseline Agent` chỉ có bộ nhớ ngắn hạn trong cùng một thread. Khi câu hỏi recall được hỏi ở thread mới, baseline gần như không còn thông tin từ phiên trước. Vì vậy `Cross-session recall` chỉ đạt `0.04`.

`Advanced Agent` lưu các fact ổn định của người dùng vào `User.md`, nên khả năng nhớ qua session tốt hơn rõ rệt. Chỉ số `Cross-session recall` đạt `0.78`, còn `Response quality` đạt `0.83`.

Đổi lại, Advanced xử lý nhiều prompt token hơn:

- Baseline: `16387`
- Advanced: `27696`

Điều này hợp lý : ở hội thoại ngắn hoặc vừa, Advanced có thể tốn token hơn vì phải nạp thêm `User.md` và thực hiện bước trích xuất profile facts.

## 2. Long-Context Stress Benchmark

Dataset: `data/advanced_long_context.json`

| Agent    | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
| -------- | ----------------- | ----------------------- | -------------------- | ---------------- | --------------------- | ----------- |
| Baseline | 686               | 26838                   | 0.00                 | 0.15             | 0                     | 0           |
| Advanced | 682               | 14882                   | 0.75                 | 0.81             | 233                   | 23          |

### Phân tích Long-Context Stress Benchmark

Stress benchmark cho thấy rõ lợi ích của compact memory.

`Baseline Agent` không có cơ chế nén, nên phải tiếp tục mang theo lịch sử hội thoại dài. Vì vậy `Prompt tokens processed` tăng lên `26838`.

`Advanced Agent` kích hoạt compact memory `23` lần. Các message cũ được tóm tắt, trong khi một số message gần nhất vẫn được giữ nguyên để xử lý follow-up. Nhờ vậy `Prompt tokens processed` giảm xuống còn `14882`.

Kết quả : compact memory chủ yếu tối ưu `Prompt tokens processed`, đặc biệt ở hội thoại dài. Nó không nhất thiết làm giảm mạnh `Agent tokens only`, vì số token agent sinh ra vẫn phụ thuộc vào độ dài câu trả lời.

## 3. So sánh khả năng nhớ qua session

Baseline gần như không nhớ được qua session mới vì không có long-term memory. Nó chỉ giữ thông tin trong thread hiện tại.

Advanced nhớ tốt hơn vì các thông tin ổn định được lưu vào `User.md`, ví dụ:

- tên người dùng
- nơi ở hiện tại
- nghề nghiệp hiện tại
- style trả lời yêu thích
- đồ uống hoặc món ăn yêu thích
- thú cưng
- mối quan tâm kỹ thuật

Nhờ persistent memory, Advanced có thể trả lời các câu hỏi recall ở thread mới tốt hơn Baseline.

## 4. Trade-off về token cost

Ở Standard Benchmark, Advanced tốn prompt tokens hơn:

- Baseline: `16387`
- Advanced: `27696`

Nguyên nhân là Advanced phải đưa nội dung `User.md` vào context và xử lý thêm bước cập nhật profile.

Ở Long-Context Stress Benchmark, Advanced lại tiết kiệm prompt tokens hơn:

- Baseline: `26838`
- Advanced: `14882`

Nguyên nhân là compact memory giúp Advanced không phải kéo nguyên văn toàn bộ lịch sử hội thoại cũ vào mỗi lượt. Thay vào đó, agent chỉ dùng summary của phần cũ cộng với các message gần nhất.

## 5. Memory growth

Baseline không ghi file memory, nên `Memory growth (bytes)` luôn là `0`.

Advanced có memory growth vì lưu thông tin vào `User.md`:

- Standard Benchmark: `415` bytes
- Long-Context Stress Benchmark: `233` bytes

Đây là chi phí cần chấp nhận để có khả năng nhớ dài hạn. Tuy nhiên, nếu không kiểm soát tốt, file memory có thể phình to, chứa thông tin cũ, hoặc lưu nhầm thông tin không ổn định.

## 6. Rủi ro của persistent memory

Một hệ thống memory dùng `User.md` có các rủi ro chính:

- Lưu sai fact nếu người dùng chỉ đang hỏi, nói đùa, hoặc đưa thông tin tạm thời.
- Giữ fact cũ bị mâu thuẫn với correction mới.
- File memory tăng dần làm prompt cost tăng theo thời gian.
- Agent có thể trả lời sai nhưng rất tự tin nếu memory mơ hồ hoặc lỗi thời.

Trong implementation hiện tại, các rủi ro này được giảm bớt bằng:

- structured fact upsert theo key
- confidence threshold trước khi ghi
- cập nhật fact mới thay cho fact cũ cùng loại
- compact memory để tránh kéo toàn bộ lịch sử cũ vào prompt

## 7. Kết luận

`Baseline Agent` đơn giản, dễ hiểu, không phát sinh file memory, và phù hợp với các hội thoại ngắn không cần nhớ qua session. Điểm yếu lớn nhất là không có cross-session recall.

`Advanced Agent` phức tạp hơn và có thể tốn nhiều prompt token hơn ở hội thoại ngắn. Đổi lại, nó nhớ người dùng tốt hơn nhờ `User.md`, đồng thời xử lý hội thoại dài hiệu quả hơn nhờ compact memory.

Kết quả benchmark thể hiện : memory system giúp AI agent hữu ích hơn, nhưng luôn đi kèm trade-off về token cost, độ phức tạp hệ thống, chất lượng dữ liệu memory, và rủi ro hallucination nếu memory không được kiểm soát tốt.
