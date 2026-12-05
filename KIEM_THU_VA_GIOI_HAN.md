# KẾT QUẢ KIỂM THỬ VÀ GIỚI HẠN

## Đầu vào đã nhận

- ZIP Project 1: **chỉ chứa** `search.py` và `searchAgents.py`, không có bộ game P1, tests gốc P1.
- ZIP Project 2: gồm code, layouts, autograder, test_cases của Pac-Man Multiagent.
- Bộ mở rộng ghép hai nguồn vào cùng cây thư mục và thêm mã mới, **không sửa** nội dung ba file lời giải của nhóm.

## Đã thử trên môi trường tạo gói

- Python **3.13.5**.
- `python -m unittest discover -s tests -v`: **4 tests passed**.
- `python autograder.py -q q2 --no-graphics`: **q2: 5/5**.
- `python autograder.py -q q3 --no-graphics`: **q3: 5/5**.
- `python autograder.py -q q4 --no-graphics`: **q4: 5/5**.
- `python -m extension.run_all --profile full`: thực thi đủ **360 P1 runs + 162 P2 episodes**, xuất CSV, bảng summary và PNG.
- `python pacman.py -l ext_search_20 -p SearchAgent -a fn=astar,heuristic=manhattanHeuristic -q`: Pac-Man tìm tới mục tiêu và thắng.

## Không diễn giải sai

1. `timeout` trong `multiagent_runs.csv` = hết **100 lượt Pac-Man**, không phải CPU time-out.
2. Đếm `leaf_evaluations` đo số lời gọi hàm evaluation; **không phải số node duy nhất**.
3. `_expanded` đo số lần sinh successor theo code Berkeley; có thể gồm trạng thái trùng.
4. Thời gian thực thi là microbenchmark phụ thuộc máy chạy. Không dùng thời gian tại đây thay cho kết quả trên máy nhóm.
5. Bản đồ P2 đổi cả kích thước, food, cấu trúc tường; không thể kết luận duy nhất kích thước là nguyên nhân.
6. Kết quả autograder P2 là kiểm thử nội bộ ba Question, không có giá trị thay thế chấm điểm thực tế và không bao phủ Project 1/3/5.
7. Người dùng nên chạy lại demo/benchmark trên Windows với Python và gói `matplotlib` của họ; môi trường tạo gói không phải máy người dùng.

## Các cách kiểm chứng nhanh

- `python -m unittest discover -s tests -v`
- `python -m extension.benchmark_search --sizes 10 --seeds 0 --repeats 1`
- `python -m extension.benchmark_multiagent --sizes 10 --seeds 0 --episodes 1 --max-moves 10 --depths 1 --eval-fn maze`
- `python -m extension.plot_results`

Nếu chạy smoke test và muốn giữ các bảng CSV full ban đầu, **sao lưu thư mục `results/` trước**, vì benchmark sẽ ghi đè CSV hiện hành.
