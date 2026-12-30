$FeynGraphPath = ParentDirectory[Directory[], 6];
$FeynGraphModel = $FeynGraphPath <> "/tests/models/Standard_Model_UFO";
Get[$FeynGraphPath <> "/crates/feyngraph-wolfram/FeynGraph.m"];
$LoadFeynArts = True;
$FeynCalcStartupMessage = False;
<< FeynCalc`
$FAVerbose = 0;

amp = FGFCAmplitude[{"H"} -> {"Z", "Z"}, 0, $FeynGraphModel] /. {
  Parameter["ee"] -> -SMP["e"],
  Parameter["sw"] -> -SMP["sin_W"],
  Parameter["cw"] -> SMP["cos_W"],
  Parameter["vev"] -> 2 SMP["m_W"] / SMP["e"] SMP["sin_W"]
};

ampFA = FCFAConvert[
  CreateFeynAmp[
    InsertFields[
      CreateTopologies[0, 1 -> 2],
      {S[1]} -> {V[2], V[2]},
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
SP[p2] = SMP["m_Z"]^2;
SP[p3] = SMP["m_Z"]^2;
SP[p2, p3] = (SMP["m_H"]^2 - SMP["m_Z"]^2 - SMP["m_Z"]^2)/2;
SP[p1, p2] = (SMP["m_H"]^2 + SMP["m_Z"]^2 - SMP["m_Z"]^2)/2;
SP[p1, p3] = (SMP["m_H"]^2 - SMP["m_Z"]^2 + SMP["m_Z"]^2)/2;

ampsq = 1/2 (amp ComplexConjugate[amp]) //
  DoPolarizationSums[#, p2] & //
  DoPolarizationSums[#, p3] & //
  Contract;
ampsqFA = 1/2 (ampFA ComplexConjugate[ampFA]) //
  DoPolarizationSums[#, p2] & //
  DoPolarizationSums[#, p3] & //
  Contract;

If[
  Simplify[ampsq - ampsqFA /. SMP["cos_W"] -> Sqrt[1 - SMP["sin_W"]^2]] === 0,
  Exit[10],
  Exit[11]
]
