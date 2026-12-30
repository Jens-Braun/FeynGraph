$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

ampLeptons = FGFCAmplitude[{"H"} -> {"ta-", "ta+"}, 0, $FeynGraphModel] /. {
  Parameter["MTA"] -> SMP["m_tau"],
  Parameter["ytau"] -> SMP["e"] SMP["m_tau"]/(Sqrt[2] SMP["m_W"] SMP["sin_W"])
};

ampLeptonsFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {S[1]} -> {F[2, {3}], -F[2, {3}]},
      InsertionLevel -> {Classes}
    ]
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True
];

SP[p1] = SMP["m_H"]^2;
SP[p2] = SMP["m_tau"]^2;
SP[p3] = SMP["m_tau"]^2;
SP[p2, p3] = (SMP["m_H"]^2 - SMP["m_tau"]^2 - SMP["m_tau"]^2)/2;
SP[p1, p2] = (SMP["m_H"]^2 + SMP["m_tau"]^2 - SMP["m_tau"]^2)/2;
SP[p1, p3] = (SMP["m_H"]^2 - SMP["m_tau"]^2 + SMP["m_tau"]^2)/2;

ampsqLeptons = (ampLeptons ComplexConjugate[ampLeptons]) //
  FermionSpinSum //
  DiracSimplify;
ampsqLeptonsFA = (ampLeptonsFA ComplexConjugate[ampLeptonsFA]) //
  FermionSpinSum //
  DiracSimplify;

ampQuarks = FGFCAmplitude[{"H"} -> {"t", "t~"}, 0, $FeynGraphModel] /. {
  Parameter["MT"] -> SMP["m_t"],
  Parameter["yt"] -> SMP["e"] SMP["m_t"]/(Sqrt[2] SMP["m_W"] SMP["sin_W"])
};

ampQuarksFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {S[1]} -> {F[3, {3}], -F[3, {3}]},
      InsertionLevel -> {Classes}
    ]
  ],
  IncomingMomenta -> {p1},
  OutgoingMomenta -> {p2, p3},
  UndoChiralSplittings -> True,
  List -> False,
  SMP -> True,
  DropSumOver -> True
];

FCClearScalarProducts[];
SP[p1] = SMP["m_H"]^2;
SP[p2] = SMP["m_t"]^2;
SP[p3] = SMP["m_t"]^2;
SP[p2, p3] = (SMP["m_H"]^2 - SMP["m_t"]^2 - SMP["m_t"]^2)/2;
SP[p1, p2] = (SMP["m_H"]^2 + SMP["m_t"]^2 - SMP["m_t"]^2)/2;
SP[p1, p3] = (SMP["m_H"]^2 - SMP["m_t"]^2 + SMP["m_t"]^2)/2;

ampsqQuarks = (ampQuarks ComplexConjugate[ampQuarks]) //
  FermionSpinSum //
  DiracSimplify;
ampsqQuarksFA = (ampQuarksFA ComplexConjugate[ampQuarksFA]) //
  FermionSpinSum //
  DiracSimplify;

If[
  Simplify[ampsqLeptons - ampsqLeptonsFA] === 0 &&
    Simplify[ampsqQuarks - ampsqQuarksFA] === 0,
  Exit[10],
  Exit[11]
]
