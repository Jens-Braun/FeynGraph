$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"t"} -> {"b", "W+"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["MT"] -> SMP["m_t"],
  Parameter["MB"] -> SMP["m_b"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {F[3, {3}]} -> {F[4, {3}], -V[3]},
      InsertionLevel -> {Particles}
    ]
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True
];

SP[p1] = SMP["m_t"]^2;
SP[p2] = SMP["m_b"]^2;
SP[p3] = SMP["m_W"]^2;
SP[p2, p3] = (SMP["m_t"]^2 - SMP["m_b"]^2 - SMP["m_W"]^2)/2;
SP[p1, p2] = (SMP["m_t"]^2 + SMP["m_b"]^2 - SMP["m_W"]^2)/2;
SP[p1, p3] = (SMP["m_t"]^2 - SMP["m_b"]^2 + SMP["m_W"]^2)/2;

ampsq = (amp ComplexConjugate[amp]) //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3] &;
ampsqFA = (ampFA ComplexConjugate[ampFA]) //
  FermionSpinSum[#, ExtraFactor -> 1/2] & //
  DiracSimplify //
  DoPolarizationSums[#, p3] &;

If[
  Simplify[ampsq - ampsqFA] === 0,
  Exit[10],
  Exit[11]
]
