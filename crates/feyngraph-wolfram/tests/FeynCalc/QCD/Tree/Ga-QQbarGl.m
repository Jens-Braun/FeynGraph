$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"a"} -> {"u", "u~", "g"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["G"] -> -SMP["g_s"]
} // Rationalize;

ampFA = FCFAConvert[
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
  List -> False,
  SMP -> True,
  DropSumOver -> True,
  FinalSubstitutions -> {SMP["m_u"] -> 0}
];

SP[p1] = QQ;
SP[p2] = 0;
SP[p3] = 0;
SP[p4] = 0;
SP[p2, p3] = QQ/2 (x1 + x2 - 1);
SP[p2, p4] = QQ/2 (1 - x2);
SP[p3, p4] = QQ/2 (1 - x1);
SP[p1, p2] = QQ/2 x1;
SP[p1, p3] = QQ/2 x2;
SP[p1, p4] = QQ/2 (2 - x1 - x2);

ampsq = (amp ComplexConjugate[amp]) //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p1, 0, VirtualBoson -> True] & //
  DoPolarizationSums[#, p4, 0, VirtualBoson -> True] & //
  FermionSpinSum //
  DiracSimplify //
  FeynAmpDenominatorExplicit;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  SUNSimplify[#, SUNNToCACF -> False] & //
  DoPolarizationSums[#, p1, 0, VirtualBoson -> True] & //
  DoPolarizationSums[#, p4, 0, VirtualBoson -> True] & //
  FermionSpinSum //
  DiracSimplify //
  FeynAmpDenominatorExplicit;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
