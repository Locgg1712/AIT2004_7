# valueIterationAgents.py
# -----------------------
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


# valueIterationAgents.py
# -----------------------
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


import mdp, util

from learningAgents import ValueEstimationAgent
import collections

# ==================== CÂU 1 (Q1): Value Iteration ====================
class ValueIterationAgent(ValueEstimationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A ValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs value iteration
        for a given number of iterations using the supplied
        discount factor.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100):
        """
          Your value iteration agent should take an mdp on
          construction, run the indicated number of iterations
          and then act according to the resulting policy.

          Some useful mdp methods you will use:
              mdp.getStates()
              mdp.getPossibleActions(state)
              mdp.getTransitionStatesAndProbs(state, action)
              mdp.getReward(state, action, nextState)
              mdp.isTerminal(state)
        """
        self.mdp = mdp
        self.discount = discount
        self.iterations = iterations
        self.values = util.Counter() # A Counter is a dict with default 0
        self.runValueIteration()

    def runValueIteration(self):
        # Write value iteration code here
        "*** YOUR CODE HERE ***"
        # Phiên bản "batch": V_k được tính hoàn toàn từ bản sao cố định V_{k-1}.
        for _ in range(self.iterations):
            newValues = util.Counter()
            for state in self.mdp.getStates():
                if self.mdp.isTerminal(state):
                    continue  # Trạng thái kết thúc giữ giá trị 0
                actions = self.mdp.getPossibleActions(state)
                if actions:
                    newValues[state] = max(self.computeQValueFromValues(state, a)
                                           for a in actions)
            self.values = newValues


    def getValue(self, state):
        """
          Return the value of the state (computed in __init__).
        """
        return self.values[state]


    def computeQValueFromValues(self, state, action):
        """
          Compute the Q-value of action in state from the
          value function stored in self.values.
        """
        "*** YOUR CODE HERE ***"
        # Q(s,a) = sum_{s'} T(s,a,s') * [R(s,a,s') + gamma * V(s')]
        return sum(prob * (self.mdp.getReward(state, action, nextState)
                           + self.discount * self.values[nextState])
                   for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action))

    def computeActionFromValues(self, state):
        """
          The policy is the best action in the given state
          according to the values currently stored in self.values.

          You may break ties any way you see fit.  Note that if
          there are no legal actions, which is the case at the
          terminal state, you should return None.
        """
        "*** YOUR CODE HERE ***"
        # pi(s) = argmax_a Q(s,a); trả về None nếu không có hành động hợp lệ.
        bestAction, bestValue = None, None
        for action in self.mdp.getPossibleActions(state):
            q = self.computeQValueFromValues(state, action)
            if bestValue is None or q > bestValue:
                bestAction, bestValue = action, q
        return bestAction #trả về hướng đi tốt nhất

    def getPolicy(self, state):
        return self.computeActionFromValues(state)

    def getAction(self, state):
        "Returns the policy at the state (no exploration)."
        return self.computeActionFromValues(state)

    def getQValue(self, state, action):
        return self.computeQValueFromValues(state, action)


# ==================== CÂU 4 (Q4 - Điểm thưởng): Prioritized Sweeping Value Iteration ====================
class PrioritizedSweepingValueIterationAgent(ValueIterationAgent):
    """
        * Please read learningAgents.py before reading this.*

        A PrioritizedSweepingValueIterationAgent takes a Markov decision process
        (see mdp.py) on initialization and runs prioritized sweeping value iteration
        for a given number of iterations using the supplied parameters.
    """
    def __init__(self, mdp, discount = 0.9, iterations = 100, theta = 1e-5):
        """
          Your prioritized sweeping value iteration agent should take an mdp on
          construction, run the indicated number of iterations,
          and then act according to the resulting policy.
        """
        self.theta = theta
        ValueIterationAgent.__init__(self, mdp, discount, iterations)

    def runValueIteration(self):
        "*** YOUR CODE HERE ***"
        states = self.mdp.getStates()

        # 1. Tính tập tiền nhiệm (predecessors) của mọi trạng thái.
        predecessors = {state: set() for state in states}
        for state in states:
            for action in self.mdp.getPossibleActions(state):
                for nextState, prob in self.mdp.getTransitionStatesAndProbs(state, action):
                    if prob > 0:
                        predecessors.setdefault(nextState, set()).add(state)

        def error(state):
            """|V(s) - max_a Q(s,a)|: mức sai lệch so với cập nhật Bellman."""
            best = max(self.computeQValueFromValues(state, a)
                       for a in self.mdp.getPossibleActions(state))
            return abs(self.values[state] - best)

        # 2-3. Đưa mọi trạng thái không kết thúc vào hàng đợi với ưu tiên -diff.
        queue = util.PriorityQueue()
        for state in states:
            if not self.mdp.isTerminal(state) and self.mdp.getPossibleActions(state):
                queue.push(state, -error(state))

        # 4. Lần lượt cập nhật trạng thái có sai lệch lớn nhất.
        for _ in range(self.iterations):
            if queue.isEmpty():
                break
            state = queue.pop()
            if not self.mdp.isTerminal(state):
                self.values[state] = max(self.computeQValueFromValues(state, a)
                                         for a in self.mdp.getPossibleActions(state))
            for pred in predecessors[state]:
                if self.mdp.isTerminal(pred) or not self.mdp.getPossibleActions(pred):
                    continue
                diff = error(pred)
                if diff > self.theta:
                    queue.update(pred, -diff)

