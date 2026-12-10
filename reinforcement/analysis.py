# analysis.py
# -----------
# Licensing Information:  You are free to use or extend these projects for
# educational purposes provided that (1) you do not distribute or publish
# solutions, (2) you retain this notice, and (3) you provide clear
# attribution to UC Berkeley, including a link to http://ai.berkeley.edu.
# 
# Attribution Information: The Pacman AI projects were developed at UC Berkeley.
# The core projects and autograders were primarily created by John DeNero
# (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# Student side autograding was added by Brad Miller, Nick Hay, and
# Pieter Abbeel (pabbeel@cs.berkeley.edu).


######################
# ANALYSIS QUESTIONS #
######################

# Set the given parameters to obtain the specified policies through
# value iteration.

# ==================== CÂU 2 (Q2): Bridge Crossing Analysis ====================
def question2():
    answerDiscount = 0.9
    answerNoise = 0.0  # Bỏ nhiễu: không còn rủi ro rơi xuống vực khi qua cầu
    return answerDiscount, answerNoise

# ==================== CÂU 3 (Q3a - Q3e): Policies (DiscountGrid) ====================
def question3a():
    # Chiết khấu thấp -> ưu tiên lối ra gần (+1); không nhiễu -> dám đi sát vực
    answerDiscount = 0.3
    answerNoise = 0.0
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3b():
    # Chiết khấu thấp -> lối ra gần; có nhiễu -> đi vòng tránh vực
    answerDiscount = 0.3
    answerNoise = 0.2
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3c():
    # Chiết khấu cao -> lối ra xa (+10); không nhiễu -> đi sát vực
    answerDiscount = 0.9
    answerNoise = 0.0
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3d():
    # Chiết khấu cao -> lối ra xa; có nhiễu -> đi vòng tránh vực
    answerDiscount = 0.9
    answerNoise = 0.2
    answerLivingReward = 0.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

def question3e():
    # Phần thưởng sống rất lớn -> không bao giờ muốn kết thúc
    answerDiscount = 0.9
    answerNoise = 0.2
    answerLivingReward = 10.0
    return answerDiscount, answerNoise, answerLivingReward
    # If not possible, return 'NOT POSSIBLE'

# ==================== CÂU 7 (Q7): Bridge Crossing Revisited ====================
def question7():
    # Với 50 tập, không có cặp (epsilon, learning rate) nào học được chính sách
    # tối ưu với xác suất > 99%: khám phá ít thì không tìm ra lối +10 ở xa,
    # khám phá nhiều (ngẫu nhiên) thì gần như không thể đi hết cây cầu hẹp
    # mà không rơi xuống vực trong vòng 50 tập.
    return 'NOT POSSIBLE'
    # If not possible, return 'NOT POSSIBLE'

if __name__ == '__main__':
    print('Answers to analysis questions:')
    import analysis
    for q in [q for q in dir(analysis) if q.startswith('question')]:
        response = getattr(analysis, q)()
        print('  Question %s:\t%s' % (q, str(response)))
