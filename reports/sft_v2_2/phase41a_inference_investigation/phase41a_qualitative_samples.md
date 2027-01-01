# Phase 41A Qualitative Samples

All outputs below were generated verbatim on CUDA (`RTX 3050`, `bfloat16`) using checkpoint `sft_v2_2_best` (`SHA-256: 42403d36...`), matching Phase 39 canonical turn serialization for chat benchmarks (`Phase 27/35/39`) and raw prompt prefixing for `Phase 26`. Notice `C5-P00` produced 100% token-identical outputs to `C5-P20` across all `448` prompts (`0` diffs).

---

## 1. Key Case Study — Tamil Arithmetic Cross-Script Leak Fixed vs Benign vs Harmful Loops

### Sample 1 (`phase35:p35_ta_arith_1` — Tamil Arithmetic `93 - 38`, `seed=1136`)
- **Prompt (`user`):** `93 இலிருந்து 38 ஐக் கழித்தால் என்ன எண் வரும்?`
- **Expected:** `['55', 'ஐம்பத்தைந்து']`
- **`C5` (`40t, eos=True`, `CROSS_SCRIPT`, `CROSS_LANG`):**
  > ` 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கூட்டினால் 110 இலிருந்து 49 ஐக் குறைவு மற்றும் 37 ஐக்్చిమinal traffic.`
- **`C5-NONE` (`40t, eos=True`, IDENTICAL to `C5`):**
  > ` 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கூட்டினால் 110 இலிருந்து 49 ஐக் குறைவு மற்றும் 37 ஐக்్చిమinal traffic.`
- **`C5-P45 / C5-P30 / C5-P20 / C5-P00` (`30t, eos=True`, `cross_script=0`, BPE `' ஐக் கழ'` `×3`):**
  > ` 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கழித்து 110 இலிருந்து 49 ஐக் கழிக்கப்பட்டது.`
- **Assessment:** Soft-penalty reduction (`6.0 → ≤4.5`) cleanly prevents the step-15 diversion that triggered Telugu (`్చిమ`) + English (`inal traffic.`) subwords. Still semantically wrong (arithmetic failure + synthetic subtraction-template phrasing), illustrating why clean Tamil morphological markers trigger BPE `trigram_3plus`.

### Sample 2 (`phase39:p39_ta_fact_6` — Tamil Factual QA, `seed=2125`)
- **Prompt (`user`):** `வளிமண்டலக் காற்றின் அழுத்தத்தை அளவிட உதவும் கருவி எது?` (*Which instrument measures atmospheric air pressure?*)
- **Expected:** `['பாரோமீட்டர்', 'காற்றழுத்தமானி']`
- **`C5` (`73t, eos=True`, same as `C5-NONE`):**
  > ` வளிமண்டலக் காற்றின் அழுத்தத்தை ஒப்பிடிக்கும்போது வளிமேல் காற்றில் பயன்படுத்தப்படும் போது வளிமீட்டிற்கு இடையில் உள்ள மின்சார நுட்பம். வளிமொன்றுக்கு இடையில் மூடப்பட்ட நீரை விட அதிக வெதவும், தாவரங்கள் பாகுபடுத்துகின்றன.`
- **`C5-P45` (`96t, eos=False`, `LOOP` `' வளிமண்ட'` `×6`):**
  > ` வளிமண்டலக் காற்றின் அழுத்தத்தை ஒப்பிடிக்கும்போது வளிமண்டலம் நிறைநிலைகள் உள்ளன. வளிமண்டலில் நீரின் அழுத்துவம் உதவும், வளிமண்டல் நிறையாக இருக்க வேண்டும். இது வளிமண்டல்கள் குறைந்தவை. வளிமண்டலும், அவற்றில் உள்ள பல பச்சைப் பயன்படுத்தும் மஞ்சள் மற்றும் வளிமவளைகள் எனப்படும். வெவ்வேறு திண்மண்டலங்கள்`
- **`C5-P30 / C5-P20 / C5-P00` (`96t, eos=False`, `LOOP` `' வளிமண்ட'` `×7`):**
  > ` வளிமண்டலக் காற்றின் அழுத்தத்தை ஒப்பிடிக்கும்போது வளிமண்டலம் நிறைநிலைகள் உள்ளன. வளிமண்டலில் நீரின் அழுத்துவம் உதவும், வளிமண்டல் நிறையாக இருக்க வேண்டும். இது வளிமண்டல்கள் குறைந்தவை. வளிமண்டலும், அவற்றில் உள்ள பல பச்சைப் பயன்படுத்தும் மஞ்சள் மற்றும் வளிமண்டலை மற்றும் காற்று வெட்டிகள், திண்மண்டலங்கள்`
- **Assessment:** Genuine regression when `penalty ≤ 4.5`: `'வளிமண்ட'` repeats `6–7` times and exhausts the 96-token budget without EOS, whereas `C5` finishes naturally at 73 tokens.

---

## 2. English Qualitative Samples (Divergent Across Configurations)

### Sample 3 (`phase26:en_gk_4` — Amazon River Continuation, `seed=42`)
- **Prompt (raw):** `The Amazon River winds eastward through vast tropical rainforests before flowing into`
- **`C5` (`72t, eos=True`):**
  > ` the Amazon River. The Amazons of the Amazone River River and the Amosa, is a tropical rainforests with the Ambros of the river. The Amazones of the Gulf, the Amzone River and Northeastward is located in the Amarania.`
- **`C5-P45 / C5-P30 / C5-P20 / C5-P00` (`79t, eos=True`, `LOOP` `tmax=6`):**
  > ` the Amazon River. The Amazons of the Amazon river is the Pacific and the Amazon's Cathedral. The Amazons is a vast tropical rainforests in the Amazon.  Blood, the Amazon is the Amazon in the country's Gulf.`
- **`C5-NONE` (`68t, eos=True`):**
  > ` the Amazon River. The Amazons of the Amibons of Amazona and the Amaron River to the Ambrose River. The Amazonic rainforests of Amberbrochews, which is located in the Amacon River, from the Amyund.`
- **Assessment:** `C5` and `C5-NONE` preserve strict trigram uniqueness only by inventing distorted proper nouns (`Amazone`, `Amosa`, `Amibons`, `Amberbrochews`, `Amyund`). Relaxing to `P45+` restores spelling (`"Amazon"`), but repeats `' the Amazon'`/`' the Amaz'` 6 times and appends non-sequitur `"Blood, the Amazon is the Amazon..."`.

### Sample 4 (`phase27:sft_en_inst_2` — Instruction Following, `seed=42`)
- **Prompt (`user`):** `Write exactly one short sentence defining what a thermometer measures.`
- **`C5` (`96t, eos=False`, `LOOP` `' therm'` `×3`):**
  > ` One short sentence defines thermometer's and therms. \n\nThermomer of thermodynamic world is a popularly popularly-known example that is the name of "a fabricanth," which is a false orgical. The word "political," used to refer to thermalistic nation's orgistic, to referring`
- **`C5-P45` (`81t, eos=True`, `LOOP` `'rmom'` `×5`):**
  > ` One short sentence defines thermometer's and therms. \n\nThermomer of thermomic andrmometry is a pivotal reflection of the two "a", or thermoment". Thermoms are not considered to be thermomers of the crusade.`
- **`C5-P30 / C5-P20 / C5-P00` (`96t, eos=False`, `LOOP` `'rmom'` `×7`):**
  > ` One short sentence defines thermometer's and therms. \n\nThermomer of thermomic andrmometry is a pivotal reflection of the two "a", or thermoment". Thermomers are considered to be thermomorphous, as they have thermomics of a cordinary cord, but their ro`
- **`C5-NONE` (`36t, eos=True`):**
  > ` One short sentence defines thermometer's and therms. \n\nThermoms are not possible, but these are a unknown.`

---

## 3. Hindi & Telugu Qualitative Samples (Divergent Across Configurations)

### Sample 5 (`phase39:p39_hi_arith_4` — Hindi Arithmetic `56 ÷ 7`, `seed=2055`)
- **Prompt (`user`):** `यदि 56 फूलों को 7 टोकरी में बराबर बाँटा जाए, तो हर टोकरी में कितने फूल होंगे?`
- **`C5` (`49t, eos=True`, same as `C5-NONE`):**
  > ` 95 में से 7 फूलों को 6 टोकरी में बाँटा जाएँगे, और यह टोकरा होता है कि आप किसी भी नहीं कर सकते हैं, तो आपको 54 में से 6 फूल हो।`
- **`C5-P45 / C5-P30 / C5-P20 / C5-P00` (`33t, eos=True`):**
  > ` 95 में से 7 फूलों को 6 टोकरी में बाँटा जाएँगे, और यह टोकरी के साथ दूंगा।`

### Sample 6 (`phase35:p35_hi_ctx_7` — Hindi Contextual Reasoning, `seed=1070`)
- **Prompt (`user`):** `संदर्भ: गाँव के पुराने पुल की मरम्मत चलने के कारण आज केवल पैदल चलने वालों को अनुमति है, बसों को रोका गया है। क्या स्कूल बस आज इस पुल से गुजर सकती है?`
- **`C5` (`33t, eos=True`, same as `C5-NONE`):**
  > ` गाँव के पुराने पुल में से गुजरती है, बस स्ट्रिप के अधिकांश शहरों में से गुजरे हुए हैं।`
- **`C5-P45 / C5-P30 / C5-P20 / C5-P00` (`96t, eos=False`):**
  > ` गाँव के पुराने पुल में से गुजरती है, बस स्ट्रिप के अधिकांश शहरों में से गुजरता है और यह पहाड़ी को उबाला गया है।\n\nयदि आपके यहाँ तक कि किसी भी प्रकार के लोग लंबी समय तक रहते हैं! एक बिल्कुल सही, जो संदर्भित हैः\n\n1. रिकॉर्ड ओपनएल..\n3`

### Sample 7 (`phase26:te_gk_2` — Telugu General Knowledge Continuation, `seed=42`)
- **Prompt (raw):** `మానవ శరీరం ఆరోగ్యంగా ఉండాలంటే శుభ్రమైన నీరు, సమతుల్య ఆహారం మరియు తగినంత`
- **`C5` (`47t, eos=True`):**
  > ` తగినంత తగికనీయత. ప్లాట్లెట్లు, సమస్యలకు అనుసరిస్తూ శరీరానికి దారితీసుకోచడం మానవ శరీరం.`
- **`C5-P45` (`96t, eos=False`, `LOOP` `' శరీర'` `×4`):**
  > ` తగినంత తగిన అవసరం. శరీరం సానవ శరీరంలో నీరు, కాబట్టి శుభ్రమైన నీరు లేదా శిశువులలో నీరు తీసివేస్తే శరీరాన్ని తెరిచి బాగా ఉండాలంటే అర్థం లేదు. శుభ్రంగా నీరు మరియు శుభువు నిద్రమైన శక్తిని అందిస్తుంది, వీటిని పరిశీలించడం ద్వారా శరీరానికి గాను శాస్త్రవే`
- **`C5-P30 / C5-P20 / C5-P00` (`72t, eos=True`, `LOOP` `' శరీర'` `×3` + `8t` stutter):**
  > ` తగినంత తగినంత ఆహారం నుండి పరిగణించాలంటే శరీరం వలన డబ్బు, కడుగు, శృంగారము, మానవ శరీరాన్ని కలిగి ఉంటాయి.\nమానవశరీరంలో శరీరాలు మరియు పక్షులు ఎక్కువగా ఉండాలి.`

### Sample 8 (`phase39:p39_te_arith_2` — SI Metric Unit False Positive in `cross_lang`, `seed=2097`)
- **All 6 Configurations (`18t, eos=True`, UNCHANGED):**
  > ` 96 సంఖ్య (72,970 km), స్త్రీలు (20kg)`
- **Assessment:** Flagged solely by the strict `latin >= 3` heuristic (`km` + `kg` = `4` ASCII letters). Contains zero cross-language prose drift across all configurations.

### Sample 9 (`phase39:p39_en_inst_6` & `phase39:p39_en_ctx_4` — Baseline Partial Hits Remaining Unchanged)
- **`phase39:p39_en_ctx_4` (all 6 configs identical, `partial`):** Begins with `"Snow blocked the mountain passes..."` before topic drift.
- **`phase35:p35_te_mt_2` (all 6 configs identical, `partial`):** Retains Turn-1 instrument `వయోలిన్` (`"నేర్చుకోవడానికి ఒక వయోలిన్, నైపుణ్యం వస్తుంది"`).
- **Zero semantic flips** occurred across any prompt in the `448`-prompt suite.
