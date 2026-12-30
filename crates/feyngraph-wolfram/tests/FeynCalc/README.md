# Running Tests
Each test is an isolated Wolfram script that calculates an amplitude with `FeynGraph+FeynCalc` and with `FeynArts+FeynCalc` independently. The final result is then checked for equivalence between the two paths. The state at which the two are compared depends on the test: tree-level tests are compared on the simplified squared-amplitude level, one-loop tests generally on amplitude level after Passarino-Veltman reduction and simplification. With a Wolfram kernel `math`, one test can be run by executing
```bash
math -script <test>.m
```
from within the containing folder. The result of the test is determined by the exit code of the Wolfram kernel:
- Exit code 10: success
- Exit code 11: Both paths ran until the end, but compared unequal
- Other exit codes can be set automatically by the Wolfram kernel on error

The script `FeynCalc.py` is a helper script to automatically run some (or all) tests and collect the results in table (and optionally a file). For example, running all QCD tests, with six tests running in parallel, and collecting all failures to a file can be done by running
```bash
./FeynCalc.py --save-failed failed.txt -j 6 QCD-Tree QCD-OneLoop
```
See `./FeynCalc.py --help` for more details.

# License

All `FeynArts+FeynCalc` tests are directly based on examples bundled with `FeynCalc`. As such, they are licensed under the same terms as `FeynCalc` itself, the GNU General Public License 3.

Copyright (C) 1990-2026 Rolf Mertig

Copyright (C) 1997-2026 Frederik Orellana

Copyright (C) 2014-2026 Vladyslav Shtabovenko

Copyright (C) 2026 Jens Braun

These tests are free software: you can redistribute them and/or modify
them under the terms of the GNU General Public License as
published by the Free Software Foundation, either version 3 of
the License, or (at your option) any later version.

These tests are distributed in the hope that they will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with FeynCalc.  If not, see <http://www.gnu.org/licenses/>.
