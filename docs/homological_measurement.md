# Homological measurement: how the ancilla readout corrects the logical operators

_AI-generated with Claude Code (text, figure and animation)._

`HomologicalMeasurement` measures a product of logical operators, all $Z$ or all $X$, with one ancilla system. This page derives, in linear algebra modulo 2, how the gadget builds this system and which ancilla outcomes correct which logical operator. The construction is the one of [Ide et al.](#reference)

**[Animation](homological_measurement/animation.html)**: the same steps, played on products of two, three and four distance-3 surface codes. GitHub only shows the source of this file. Download it and open it in a browser.

[![Ancilla system between two surface codes, with its readout](homological_measurement/readout_2_codes.svg)](homological_measurement/animation.html)

_Two surface codes after the ancilla readout. Boxes are the new checks and circles are the ancilla qubits with their outcomes. This is the [example](#example-two-surface-codes) at the end of this page._

## Notation

The page measures a product of $Z$ operators. For a product of $X$ operators, swap $X$ and $Z$ everywhere.

Vectors are columns over $\mathbb{F}_2$ and all sums are modulo 2. $\langle u, v \rangle = u^\top v$, $\mathbf{1}$ is the all-ones vector and $e_i$ is a unit vector. $X(u)$ and $Z(u)$ are the products of $X$ and $Z$ on the support of $u$. $X(u)$ and $Z(v)$ commute when $\langle u, v \rangle = 0$.

| Symbol | Meaning |
|---|---|
| $H_X$, $H_Z$ | checks of all the codes together, on $n$ data qubits, with $H_X H_Z^\top = 0$ |
| $x_j$, $z_j$ | supports of $\bar X_j$ and $\bar Z_j$, with $H_Z x_j = 0$, $H_X z_j = 0$ and $\langle x_i, z_j \rangle = \delta_{ij}$ |
| $M$ | the measured logical qubits |
| $z = \sum_{j \in M} z_j$ | support of the measured product, of weight $w$ |

## 1. Ancilla system

**New checks.** There is one new $Z$ check per qubit in the support of $z$. Let $f_1$ be the $n \times w$ matrix whose columns are the unit vectors of these qubits. Then $f_1 \mathbf{1} = z$.

**Ancilla qubits.** A new check cannot act on its data qubit alone: it would anticommute with the $X$ checks that contain this qubit. So each $X$ check that meets the support is extended with one ancilla qubit, which the new checks share. The matrix $\delta_1$ has one row per ancilla qubit and one column per new check. Its first rows are the non-zero rows of $H_X f_1$. The matrix $f_0$ records which $X$ check each ancilla qubit belongs to, so that

```math
H_X f_1 = f_0 \, \delta_1 .
```

**More ancilla qubits.** Algorithm 1 of the paper adds rows of weight 2 to $\delta_1$, with zero columns in $f_0$, until the Cheeger constant of the graph is at least 1. This keeps the equation above and protects the distance. It also means that $\delta_1 v \neq 0$ for every non-zero $v$ of weight at most $w/2$.

Two facts about $\delta_1$ carry the rest of the page:

- **Every row of $\delta_1$ has even weight**, so $\delta_1 \mathbf{1} = 0$. For the first rows, this is $H_X f_1 \mathbf{1} = H_X z = 0$.
- **$\ker \delta_1$ contains only $0$ and $\mathbf{1}$.** If $v$ has weight above $w/2$, then $\mathbf{1} + v$ has weight below $w/2$ and $\delta_1 v = \delta_1 (\mathbf{1} + v)$. This is non-zero unless $v = \mathbf{1}$.

Taking orthogonal complements gives the image of the transpose:

```math
\mathrm{im} \, \delta_1^\top = (\ker \delta_1)^\perp = \lbrace s : \mathbf{1}^\top s = 0 \rbrace . \qquad (1)
```

**Cycle checks.** The space $C = \ker \delta_1^\top$ holds the cycles of the ancilla graph. With $a$ ancilla qubits, its dimension is $a - w + 1$. Each cycle $c$ gives an operator $X(c)$ that commutes with all the new checks, so it must be a stabilizer of the merged code. Some already are. If $v^\top H_X = 0$, the $X$ checks in $v$ multiply to the identity on the codes, and to the cycle $v^\top f_0$ on the ancilla. With $V$ the space of these cycles, $\delta_0$ only adds the missing ones:

```math
C = V \oplus \mathrm{rowspace}(\delta_0) .
```

For surface codes the checks are independent and $V = 0$. For toric codes $V \neq 0$. Algorithm 2 of the paper searches for a $\delta_0$ with low-weight rows. This search is random and is the only step that uses the `seed` of the gadget, so the corrections below do not depend on it.

## 2. Merged code

With the data qubits first and the ancilla qubits second, the checks of the merged code are

```math
H_X' = \begin{pmatrix} H_X & f_0 \\ 0 & \delta_0 \end{pmatrix},
\qquad
H_Z' = \begin{pmatrix} H_Z & 0 \\ f_1^\top & \delta_1^\top \end{pmatrix}.
```

They commute, because

```math
H_X' H_Z'^\top = \begin{pmatrix} H_X H_Z^\top & H_X f_1 + f_0 \delta_1 \\ 0 & \delta_0 \delta_1 \end{pmatrix} = 0 .
```

**Result of the measurement.** Add up all the new checks:

```math
\mathbf{1}^\top \begin{pmatrix} f_1^\top & \delta_1^\top \end{pmatrix} = \begin{pmatrix} z^\top & 0 \end{pmatrix}.
```

Every ancilla qubit cancels, so the product of their outcomes is the value of $Z(z)$, the measured product.

## 3. The linear system of the correction

The data operator $X(x)$ of a logical operator violates the new checks

```math
s = f_1^\top x .
```

The merge randomises its value, unless it is extended with $X$ on some ancilla qubits $y$. The extended operator $X(x, y)$ commutes with all the $Z$ checks of the merged code when

```math
\delta_1^\top y = f_1^\top x . \qquad (2)
```

**When it has a solution.** By (1), it has one exactly when $\mathbf{1}^\top f_1^\top x = \langle z, x \rangle = 0$, that is when $X(x)$ commutes with the measured product. So:

- for $j \notin M$, $\bar X_j$ has a correction;
- for $j \in M$, $\bar X_j$ has none, since $\langle z, x_j \rangle = 1$. The measurement destroys its value;
- a product of an even number of measured $\bar X_j$ has one again.

**Reference check.** The compiler tracks each logical operator on its own, so each needs its own set $y_j$. The gadget fixes one new check, with index $0$, and solves

```math
\delta_1^\top y_j = f_1^\top x_j + \langle z, x_j \rangle \, e_0 . \qquad (3)
```

The right side now always has even weight, so a solution exists. Take a set $J$ of logical qubits with an even number in $M$, and add up their equations. The $e_0$ terms cancel:

```math
\delta_1^\top \Big( \sum_{j \in J} y_j \Big) = f_1^\top \Big( \sum_{j \in J} x_j \Big) .
```

So $y_J = \sum_{j \in J} y_j$ solves (2) for the product $\bar X_J = \prod_{j \in J} \bar X_j$. The individual $y_j$ give the right correction for every product that survives, whichever reference is used.

**On the graph.** When all rows of $\delta_1$ have weight 2, ancilla qubits are edges between two checks. Then (3) asks for edges that touch the checks of the right side an odd number of times, and the others an even number of times. In the surface code examples the right side has two checks, and $y_j$ is a route between them.

**Solving it.** All the operators share the matrix $\delta_1^\top$, and only the right side of (3) changes. `PPM._find_corrections` puts the right sides in the columns of one matrix and solves for all the $y_j$ together, in two steps:

1. **Peeling.** A row of $\delta_1^\top$ with a single unknown fixes this unknown, which can then leave other rows with a single one. This takes linear time.
2. **Gaussian elimination**, once, for the rows and unknowns that are left.

The reference check is picked once, so all the operators use the same one. With two different references, $e_0$ would not cancel and the product would get a wrong correction.

## 4. What the ancilla outcomes say

Write the $X$ outcome of ancilla qubit $e$ as $(-1)^{m_e}$.

**Correction rule.** Take $x$ and $y$ that satisfy (2).

1. Before the merge the ancilla qubits are in $\lvert + \rangle$, so $X(y) = +1$ and $X(x, y)$ has the value of $X(x)$.
2. $X(x, y)$ commutes with every check of the merged code, so the merge does not change its value.
3. The readout gives $X(y)$ the value $(-1)^{\langle m, y \rangle}$.

Therefore

```math
X(x)_{\text{after}} = (-1)^{\langle m, y \rangle} \, X(x)_{\text{before}} . \qquad (4)
```

The gadget attaches the outcomes in $y_j$ to $\bar X_j$ as its correction.

**The choice of solution does not matter.** Two solutions of (3) differ by a cycle $c \in C$. $X(c)$ is a stabilizer that starts at $+1$, so $\langle m, c \rangle = 0$ without noise. With noise, the repeated rounds of these checks are what lets the decoder find wrong outcomes.

**Structure of the outcomes.** Without noise, $\langle m, c \rangle = 0$ for every cycle, so

```math
m \in C^\perp = (\ker \delta_1^\top)^\perp = \mathrm{im} \, \delta_1 ,
\qquad m = \delta_1 g .
```

The vector $g$ splits the new checks in two sides. It is unique up to $g \to g + \mathbf{1}$, since $\ker \delta_1 = \lbrace 0, \mathbf{1} \rbrace$. Choosing $g_0 = 0$ puts the reference check on side 0. Then, by (3),

```math
\langle m, y_j \rangle = g^\top \delta_1^\top y_j = \langle g, f_1^\top x_j \rangle = \langle f_1 g, x_j \rangle .
```

This is the sign that $\bar X_j$ picks up from a $Z$ error on the data qubits $f_1 g$. **So the readout says which data qubits received a $Z$ during the merge**, and the correction undoes its effect on the logical operators.

The other choice, $g + \mathbf{1}$, adds $Z(f_1 \mathbf{1}) = Z(z)$, the measured product itself. It flips all the measured $\bar X_j$ together. The ancilla cannot tell the two apart. This is the value of a single measured $\bar X_j$, which the measurement destroys, and it cancels in every product that survives.

## Example: two surface codes

Measure $\bar Z_A \bar Z_B$ on two distance-3 rotated surface codes. Here $w = 6$, and the new checks are ordered A1, A2, A3, B1, B2, B3. The gadget uses $a = 7$ ancilla qubits: four from the $X$ checks of the codes (0 to 3) and three from Algorithm 1 (4 to 6).

```math
\delta_1^\top = \begin{pmatrix}
1 & 0 & 0 & 0 & 1 & 0 & 1 \\
1 & 1 & 0 & 0 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 1 & 0 & 1 & 0 & 0 \\
0 & 0 & 1 & 1 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 & 0 & 1 & 1
\end{pmatrix},
\qquad
\delta_0 = \begin{pmatrix}
1 & 1 & 0 & 0 & 0 & 1 & 1 \\
0 & 0 & 1 & 1 & 1 & 0 & 1
\end{pmatrix}.
```

There are $7 - 6 + 1 = 2$ independent cycles, the rows of $\delta_0$.

**Corrections.** $\bar X_A$ crosses the support at A1 and $\bar X_B$ at B1. The reference check is A1.

- $\delta_1^\top y_A = e_{A1} + e_{A1} = 0$, so $y_A = 0$.
- $\delta_1^\top y_B = e_{B1} + e_{A1}$. This is column 4 of $\delta_1^\top$, so $y_B = e_4$.

**Readout.** Suppose the outcomes are those of the figure, with $-1$ on the ancilla qubits 0, 1, 3 and 4:

```math
m = (1, 1, 0, 1, 1, 0, 0)^\top = \delta_1 g ,
\qquad g = (0, 1, 0, 1, 1, 0)^\top .
```

Both cycles have even parity, as they should. $\langle m, y_A + y_B \rangle = m_4 = 1$, so $\bar X_A \bar X_B$ was flipped. $g$ gives the same answer: the crossing B1 is on side 1 and the crossing A1 is on side 0.

**Another solution.** Adding the second cycle to $y_B$ gives the ancilla qubits 2, 3 and 6, the route B1, B2, B3, A1. Its parity is $m_2 + m_3 + m_6 = 1$ again.

**Three and four codes.** The same computation gives the sets below. They are the routes shown in the animation.

| | 2 codes | 3 codes | 4 codes |
|---|---|---|---|
| New checks, ancilla qubits, cycles | 6, 7, 2 | 9, 13, 5 | 12, 20, 9 |
| $y_A$ | none | none | none |
| $y_B$ | 4 | 6 | 8 |
| $y_C$ | | 0, 1, 7 | 0, 1, 9 |
| $y_D$ | | | 2, 3, 8, 10 |

## Reference

B. Ide, M. G. Gowda, P. J. Nadkarni and G. Dauphinais, "Fault-Tolerant Logical Measurements via Homological Measurement", _Physical Review X_ **15**, 021088 (2025). [doi:10.1103/PhysRevX.15.021088](https://doi.org/10.1103/PhysRevX.15.021088), [arXiv:2410.02753](https://arxiv.org/abs/2410.02753). The paper measures a product of $X$ operators and writes $\partial_1$, $\partial_0$ for $\delta_1$, $\delta_0$.
