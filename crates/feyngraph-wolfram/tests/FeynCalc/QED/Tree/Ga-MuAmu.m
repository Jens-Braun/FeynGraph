$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"a"} -> {"mu-", "mu+"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {V[1]} -> {F[2, {2}], -F[2, {2}]},
      InsertionLevel -> {Classes},
      Restrictions -> QEDOnly
    ]
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  FinalSubstitutions -> {SMP["m_mu"] -> 0}
];

SP[p1] = QQ;
SP[p2] = 0;
SP[p3] = 0;
SP[p2, p3] = QQ/2;
SP[p1, p2] = QQ/2;
SP[p1, p3] = QQ/2;

ampsq = (amp ComplexConjugate[amp]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, 0, VirtualBoson -> True] &;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, 0, VirtualBoson -> True] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
