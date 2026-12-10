# search.py
# ---------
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


"""
In search.py, you will implement generic search algorithms which are called by
Pacman agents (in searchAgents.py).
"""

import util

class SearchProblem:
    """
    This class outlines the structure of a search problem, but doesn't implement
    any of the methods (in object-oriented terminology: an abstract class).

    You do not need to change anything in this class, ever.
    """

    def getStartState(self):
        """
        Returns the start state for the search problem.
        """
        util.raiseNotDefined()

    def isGoalState(self, state):
        """
          state: Search state

        Returns True if and only if the state is a valid goal state.
        """
        util.raiseNotDefined()

    def getSuccessors(self, state):
        """
          state: Search state

        For a given state, this should return a list of triples, (successor,
        action, stepCost), where 'successor' is a successor to the current
        state, 'action' is the action required to get there, and 'stepCost' is
        the incremental cost of expanding to that successor.
        """
        util.raiseNotDefined()

    def getCostOfActions(self, actions):
        """
         actions: A list of actions to take

        This method returns the total cost of a particular sequence of actions.
        The sequence must be composed of legal moves.
        """
        util.raiseNotDefined()


def tinyMazeSearch(problem):
    """
    Returns a sequence of moves that solves tinyMaze.  For any other maze, the
    sequence of moves will be incorrect, so only use this for tinyMaze.
    """
    from game import Directions
    s = Directions.SOUTH
    w = Directions.WEST
    return  [s, s, w, s, w, w, s, w]

#  HÀM DÙNG CHUNG CHO CÂU 1, 2, 3, 4 
def _graphSearch(problem: SearchProblem, fringe, push):
    """
    Thuật toán tìm kiếm đồ thị tổng quát (graph search).

    fringe: cấu trúc dữ liệu biên (Stack / Queue / PriorityQueue trong util.py).
    push(fringe, state, actions, cost): hàm đưa một nút vào biên; mỗi thuật
    toán chỉ khác nhau ở cách quản lý biên.
    Một nút gồm (trạng thái, danh sách hành động từ đầu, tổng chi phí g).
    Trạng thái chỉ được đánh dấu "đã mở rộng" khi được lấy ra khỏi biên,
    nên không bao giờ mở rộng một trạng thái hai lần.
    """
    start = problem.getStartState()
    push(fringe, start, [], 0)
    expanded = set() #tạo tập rỗng.
    while not fringe.isEmpty(): #lặp đến khi hết nút khám phá
        state, actions, cost = fringe.pop() #lấy đúng quy tắc của thuật toán
        if state in expanded:
            continue #có r bỏ qua
        if problem.isGoalState(state):
            return actions
        expanded.add(state) #thêm vào tập rỗng nếu k phải đích
        for successor, action, stepCost in problem.getSuccessors(state): #lấy ô hàng xóm  , chi phí và hướng 
            if successor not in expanded:#chưa có ở rỗng -> tạo đường đi mới 
                push(fringe, successor, actions + [action], cost + stepCost) 
    return []  # Không tìm thấy lời giải

# ==================== CÂU 1 (Q1): Depth First Search (DFS) ====================
def depthFirstSearch(problem: SearchProblem):
    """
    Search the deepest nodes in the search tree first.

    Your search algorithm needs to return a list of actions that reaches the
    goal. Make sure to implement a graph search algorithm.

    To get started, you might want to try some of these simple commands to
    understand the search problem that is being passed in:

    print("Start:", problem.getStartState())
    print("Is the start a goal?", problem.isGoalState(problem.getStartState()))
    print("Start's successors:", problem.getSuccessors(problem.getStartState()))
    """
    "*** YOUR CODE HERE ***"
    # Biên là ngăn xếp (LIFO): luôn mở rộng nút sâu nhất trước.
    return _graphSearch(problem, util.Stack(),
                        lambda f, s, a, c: f.push((s, a, c)))

# ==================== CÂU 2 (Q2): Breadth First Search (BFS) ====================
def breadthFirstSearch(problem: SearchProblem):
    """Search the shallowest nodes in the search tree first."""
    "*** YOUR CODE HERE ***"
    # Biên là hàng đợi (FIFO): mở rộng theo từng lớp độ sâu.
    return _graphSearch(problem, util.Queue(),
                        lambda f, s, a, c: f.push((s, a, c)))

# ==================== CÂU 3 (Q3): Uniform Cost Search (UCS) ====================
def uniformCostSearch(problem: SearchProblem):
    """Search the node of least total cost first."""
    "*** YOUR CODE HERE ***"
    # Biên là hàng đợi ưu tiên theo g(n) = tổng chi phí đường đi.
    return _graphSearch(problem, util.PriorityQueue(),
                        lambda f, s, a, c: f.push((s, a, c), c))

def nullHeuristic(state, problem=None):
    """
    A heuristic function estimates the cost from the current state to the nearest
    goal in the provided SearchProblem.  This heuristic is trivial.
    """
    return 0

# ==================== CÂU 4 (Q4): A* Search ====================
def aStarSearch(problem: SearchProblem, heuristic=nullHeuristic):
    """Search the node that has the lowest combined cost and heuristic first."""
    "*** YOUR CODE HERE ***"
    # Biên là hàng đợi ưu tiên theo f(n) = g(n) + h(n).
    return _graphSearch(problem, util.PriorityQueue(),
                        lambda f, s, a, c: f.push((s, a, c), c + heuristic(s, problem)))


# Abbreviations
bfs = breadthFirstSearch
dfs = depthFirstSearch
astar = aStarSearch
ucs = uniformCostSearch
