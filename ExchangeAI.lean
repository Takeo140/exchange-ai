/-!
  ExchangeAI.lean
  Lean blueprint for the exchange AI prototypes: order matching,
  quantity conservation, surveillance flags, and risk limits.
  License: Apache 2.0
-/

namespace ExchangeAI

inductive Side where
  | buy
  | sell
deriving DecidableEq, Repr

structure Order where
  side : Side
  price : Nat
  qty : Nat
  time : Nat
deriving Repr

/-- A buy and a sell cross when the buy price reaches the sell price. -/
def crosses (b s : Order) : Bool :=
  b.side == Side.buy && s.side == Side.sell && decide (s.price ≤ b.price)

/-- Matched quantity is the smaller side; the rest stays on the book. -/
def matchedQty (b s : Order) : Nat :=
  min b.qty s.qty

def buyRemainder (b s : Order) : Nat :=
  b.qty - matchedQty b s

def sellRemainder (b s : Order) : Nat :=
  s.qty - matchedQty b s

theorem matched_le_buy (b s : Order) : matchedQty b s ≤ b.qty :=
  Nat.min_le_left _ _

theorem matched_le_sell (b s : Order) : matchedQty b s ≤ s.qty :=
  Nat.min_le_right _ _

/-- Quantity is conserved on the buy side: matched plus remainder
    is exactly the original order. Nothing is created or lost. -/
theorem buy_conservation (b s : Order) :
    matchedQty b s + buyRemainder b s = b.qty := by
  unfold buyRemainder
  exact Nat.add_sub_cancel' (matched_le_buy b s)

theorem sell_conservation (b s : Order) :
    matchedQty b s + sellRemainder b s = s.qty := by
  unfold sellRemainder
  exact Nat.add_sub_cancel' (matched_le_sell b s)

/-- Price-time priority: earlier orders at the same price go first. -/
def priorityBefore (a b : Order) : Bool :=
  decide (b.price < a.price) ||
    (a.price == b.price && decide (a.time < b.time))

theorem priority_irreflexive (a : Order) : priorityBefore a a = false := by
  unfold priorityBefore
  simp

/-- Risk gate: an order is accepted only inside position and
    notional limits. -/
structure RiskLimits where
  maxQty : Nat
  maxNotional : Nat
deriving Repr

def acceptOrder (lim : RiskLimits) (o : Order) : Bool :=
  decide (o.qty ≤ lim.maxQty) && decide (o.price * o.qty ≤ lim.maxNotional)

theorem accepted_within_qty {lim : RiskLimits} {o : Order}
    (h : acceptOrder lim o = true) : o.qty ≤ lim.maxQty := by
  unfold acceptOrder at h
  simp at h
  exact h.1

theorem accepted_within_notional {lim : RiskLimits} {o : Order}
    (h : acceptOrder lim o = true) :
    o.price * o.qty ≤ lim.maxNotional := by
  unfold acceptOrder at h
  simp at h
  exact h.2

/-- Surveillance: a trade far from the reference price is flagged. -/
def flagged (reference price tolerance : Nat) : Bool :=
  decide (reference + tolerance < price) ||
    decide (price + tolerance < reference)

theorem unflagged_near_reference {reference price tolerance : Nat}
    (h : flagged reference price tolerance = false) :
    price ≤ reference + tolerance ∧ reference ≤ price + tolerance := by
  unfold flagged at h
  simp at h
  constructor <;> omega

end ExchangeAI
