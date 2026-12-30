$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

ampQQ = FGFCAmplitude[{"a"} -> {"u", "u~"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"]
} // Rationalize // ChangeDimension[#, D] &;

ampQQG = FGFCAmplitude[{"a"} -> {"u", "u~", "g"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["G"] -> -SMP["g_s"]
} // Rationalize // ChangeDimension[#, D] &;

ampQQFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {V[1]} -> {F[3, {1}], -F[3, {1}]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD"
    ]
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

ampQQGFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 3],
      {V[1]} -> {F[3, {1}], -F[3, {1}], V[5]},
      InsertionLevel -> {Classes},
      Model -> "SMQCD"
    ]
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3, p4},
  UndoChiralSplittings -> True,
  ChangeDimension -> D,
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

$FCDefaultLightconeVectorN = n;
$FCDefaultLightconeVectorNB = nb;
ScalarProduct[nb] = 0;
ScalarProduct[n, nb] = 2;
ScalarProduct[n] = 0;
ScalarProduct[p4] = 0;
ScalarProduct[p2, n] = 0;
ScalarProduct[p3, nb] = 0;
LightConePerpendicularComponent[Momentum[p2], Momentum[n], Momentum[nb]] = 0;
LightConePerpendicularComponent[Momentum[p3], Momentum[n], Momentum[nb]] = 0;
LightConePerpendicularComponent[Momentum[p2, D], Momentum[n, D], Momentum[nb, D]] = 0;
LightConePerpendicularComponent[Momentum[p3, D], Momentum[n, D], Momentum[nb, D]] = 0;
DataType[la, FCVariable] = True;
spinorDecomposeD[ex_, cMoms_List, acMoms_List, n_, nb_] := Block[
  {expr, holdDOT, res, Pmin, Pplus, hold},
  Pmin = GSD[nb, n]/4;
  Pplus = GSD[n, nb]/4;
  expr = ex /. DOT -> holdDOT;
  expr = expr //. {
    holdDOT[Spinor[c_. Momentum[mom_, D], r___], rest___] /; MemberQ[cMoms, mom] :>
      holdDOT[hold[Spinor][c Momentum[mom, D], r], Pmin, rest],
    holdDOT[rest___, Spinor[c_. Momentum[mom_, D], r___]] /; MemberQ[cMoms, mom] :>
      holdDOT[rest, Pplus, hold[Spinor][c Momentum[mom, D], r]],
    holdDOT[Spinor[c_. Momentum[mom_, D], r___], rest___] /; MemberQ[acMoms, mom] :>
      holdDOT[hold[Spinor][c Momentum[mom, D], r], Pplus, rest],
    holdDOT[rest___, Spinor[c_. Momentum[mom_, D], r___]] /; MemberQ[acMoms, mom] :>
      holdDOT[rest, Pmin, hold[Spinor][c Momentum[mom, D], r]]
  };
  res = expr /. holdDOT -> DOT /. hold -> Identity;
  res
];

born = ampQQ //
  ToLightConeComponents //
  spinorDecomposeD[#, {p2}, {p3}, n, nb] & //
  DiracSimplify;

bornsq = SUNSimplify[born ComplexConjugate[born]] //
  Simplify;

real = ampQQG //
  FCReplaceMomenta[#, {p1 -> p2 + p3 + p4}] & //
  FeynAmpDenominatorExplicit //
  ToLightConeComponents //
  DiracSimplify //
  FCReplaceMomenta[#, {p4 -> la^2 p4}] & //
  Series[#, {la, 0, -2}] & //
  Normal //
  DotSimplify //
  DiracSimplify[#, DiracOrder -> {n, nb, Polarization}] & //
  ReplaceAll[#, la -> 1] & //
  spinorDecomposeD[#, {p2}, {p3}, n, nb] & //
  DiracSimplify;

realsq = (real ComplexConjugate[real]) //
  SUNSimplify //
  DoPolarizationSums[#, p4, aux] &;

res = 1/(32 Pi^2) realsq/bornsq //
  ReplaceAll[#, SMP["g_s"] -> Sqrt[4 Pi SMP["alpha_s"]]] & //
  Simplify;

bornFA = ampQQFA //
  ToLightConeComponents //
  spinorDecomposeD[#, {p2}, {p3}, n, nb] & //
  DiracSimplify;

bornsqFA = SUNSimplify[bornFA ComplexConjugate[bornFA]] //
  Simplify;

realFA = ampQQGFA //
  FCReplaceMomenta[#, {p1 -> p2 + p3 + p4}] & //
  FeynAmpDenominatorExplicit //
  ToLightConeComponents //
  DiracSimplify //
  FCReplaceMomenta[#, {p4 -> la^2 p4}] & //
  Series[#, {la, 0, -2}] & //
  Normal //
  DotSimplify //
  DiracSimplify[#, DiracOrder -> {n, nb, Polarization}] & //
  ReplaceAll[#, la -> 1] & //
  spinorDecomposeD[#, {p2}, {p3}, n, nb] & //
  DiracSimplify;

realsqFA = (realFA ComplexConjugate[realFA]) //
  SUNSimplify //
  DoPolarizationSums[#, p4, aux] &;

resFA = 1/(32 Pi^2) realsqFA/bornsqFA //
  ReplaceAll[#, SMP["g_s"] -> Sqrt[4 Pi SMP["alpha_s"]]] & //
  Simplify;

If[
  Simplify[res - resFA] === 0,
  Exit[10],
  Exit[11]
]
