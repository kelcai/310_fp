"""Thermodynamic engine for the wind-tunnel nozzle + diffuser virtual lab.

This package contains NO user-interface code. It can be imported and tested
on its own (see ``tests/``). Modules:

* ``properties``  - ideal-gas air property model (constant specific heats).
* ``geometry``    - wind-tunnel section layout and the two selectable shapes.
* ``losses``      - total-pressure loss correlations (friction, expansion, screens).
* ``solver``      - SSSF marching solver (mass + energy + loss balances).
* ``performance`` - engineering metrics and operating-limit warnings.
* ``validation``  - conservation and numerical-stability checks.
"""
