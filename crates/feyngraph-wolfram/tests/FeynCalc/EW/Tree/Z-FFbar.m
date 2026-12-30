$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

ampNeutrinos = FGFCAmplitude[{"Z"} -> {"vt", "vt~"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["cw"] -> SMP["cos_W"]
};

ampNeutrinosFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {V[2]} -> {F[1, {3}], -F[1, {3}]},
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

SP[p1] = SMP["m_Z"]^2;
SP[p2] = 0;
SP[p3] = 0;
SP[p2, p3] = (SMP["m_Z"]^2 - 0^2 - 0^2)/2;
SP[p1, p2] = (SMP["m_Z"]^2 + 0^2 - 0^2)/2;
SP[p1, p3] = (SMP["m_Z"]^2 - 0^2 + 0^2)/2;

ampsqNeutrinos = (ampNeutrinos ComplexConjugate[ampNeutrinos]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;
ampsqNeutrinosFA = (ampNeutrinosFA ComplexConjugate[ampNeutrinosFA]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;

ampLeptons = FGFCAmplitude[{"Z"} -> {"ta-", "ta+"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["cw"] -> SMP["cos_W"],
  Parameter["MTA"] -> SMP["m_tau"]
} // Rationalize;

ampLeptonsFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {V[2]} -> {F[2, {3}], -F[2, {3}]},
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
SP[p1] = SMP["m_Z"]^2;
SP[p2] = SMP["m_tau"]^2;
SP[p3] = SMP["m_tau"]^2;
SP[p2, p3] = (SMP["m_Z"]^2 - SMP["m_tau"]^2 - SMP["m_tau"]^2)/2;
SP[p1, p2] = (SMP["m_Z"]^2 + SMP["m_tau"]^2 - SMP["m_tau"]^2)/2;
SP[p1, p3] = (SMP["m_Z"]^2 - SMP["m_tau"]^2 + SMP["m_tau"]^2)/2;

ampsqLeptons = (ampLeptons ComplexConjugate[ampLeptons]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;
ampsqLeptonsFA = (ampLeptonsFA ComplexConjugate[ampLeptonsFA]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;

ampUpQuarks = FGFCAmplitude[{"Z"} -> {"t", "t~"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["cw"] -> SMP["cos_W"],
  Parameter["MT"] -> SMP["m_t"]
};

ampUpQuarksFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {V[2]} -> {F[3, {3}], -F[3, {3}]},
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
SP[p1] = SMP["m_Z"]^2;
SP[p2] = SMP["m_t"]^2;
SP[p3] = SMP["m_t"]^2;
SP[p2, p3] = (SMP["m_Z"]^2 - SMP["m_t"]^2 - SMP["m_t"]^2)/2;
SP[p1, p2] = (SMP["m_Z"]^2 + SMP["m_t"]^2 - SMP["m_t"]^2)/2;
SP[p1, p3] = (SMP["m_Z"]^2 - SMP["m_t"]^2 + SMP["m_t"]^2)/2;

ampsqUpQuarks = (ampUpQuarks ComplexConjugate[ampUpQuarks]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;
ampsqUpQuarksFA = (ampUpQuarksFA ComplexConjugate[ampUpQuarksFA]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;

ampDownQuarks = FGFCAmplitude[{"Z"} -> {"b", "b~"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["cw"] -> SMP["cos_W"],
  Parameter["MB"] -> SMP["m_b"]
} // Rationalize;

ampDownQuarksFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {V[2]} -> {F[4, {3}], -F[4, {3}]},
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
SP[p1] = SMP["m_Z"]^2;
SP[p2] = SMP["m_b"]^2;
SP[p3] = SMP["m_b"]^2;
SP[p2, p3] = (SMP["m_Z"]^2 - SMP["m_b"]^2 - SMP["m_b"]^2)/2;
SP[p1, p2] = (SMP["m_Z"]^2 + SMP["m_b"]^2 - SMP["m_b"]^2)/2;
SP[p1, p3] = (SMP["m_Z"]^2 - SMP["m_b"]^2 + SMP["m_b"]^2)/2;

ampsqDownQuarks = (ampDownQuarks ComplexConjugate[ampDownQuarks]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;
ampsqDownQuarksFA = (ampDownQuarksFA ComplexConjugate[ampDownQuarksFA]) //
  FermionSpinSum //
  DiracSimplify //
  DoPolarizationSums[#, p1, ExtraFactor -> 1/3] &;

If[
  Simplify[ampsqNeutrinos - ampsqNeutrinosFA /. SMP["cos_W"] -> Sqrt[1 - SMP["sin_W"]^2]] === 0 &&
    Simplify[ampsqLeptons - ampsqLeptonsFA /. SMP["cos_W"] -> Sqrt[1 - SMP["sin_W"]^2]] === 0 &&
    Simplify[ampsqUpQuarks - ampsqUpQuarksFA /. SMP["cos_W"] -> Sqrt[1 - SMP["sin_W"]^2]] === 0 &&
    Simplify[ampsqDownQuarks - ampsqDownQuarksFA /. SMP["cos_W"] -> Sqrt[1 - SMP["sin_W"]^2]] === 0,
  Exit[10],
  Exit[11]
]
