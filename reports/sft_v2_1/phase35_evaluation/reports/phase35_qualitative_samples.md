# Phase 35 Qualitative Evaluation Samples

All outputs below are copied verbatim from the locked evaluation logs (`controlled_preferred`: `T=0.8, top_k=40, top_p=0.9, rep_pen=1.15, ngram=3`; `greedy`: unpenalized deterministic).

## Real Grammar & Register Improvement (Phase 27 TA) — `sft_ta_conv_1` (`ta` | `conversational_continuation` | `controlled_preferred`)
- **Prompt**: `U: தமிழ்நாட்டில் பாயும் இரண்டு முக்கிய ஆறுகளின் பெயர்களைக் கூறுங்கள். | A: காவிரி மற்றும் வைகை ஆகியவை தமிழ்நாட்டில் பாயும் இரண்டு முக்கிய ஆறுகளாகும்.<|eos|> | U: அவற்றில் எந்த ஆறு மதுரை நகரின் வழியாகப் பாய்கிறது? | A: `
- **Expected Answers**: `['வைகை']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=False`): (சோழி) (கே. சி. க. மு. கி. மா. கமீ.) : ஆறு மதுரை, இளம்பரம், கன்னியாகுமரி போன்றவற்றில் மிகுந்த ஆறுகளாகப் பழைய நிலைகளிலும் பாய்கிறது. /  / ஈழத்து / நிலங்குப் பகுதியினைக் காணப்படும் ஆறுகள் / நீளக் கடல் பகுதியில்
- **sft_v1** (`tok=24`, `eos=True`, `auto_hit=True`, `mix=False`): காவிரி மற்றும் வைகை ஆகியவை தமிழ்நாட்டில் பாயும் தாமதம் ஆகும்.
- **sft_v2_1** (`tok=20`, `eos=True`, `auto_hit=True`, `mix=False`): காவிரி மற்றும் வைகை ஆகியவை தமிழ்நாட்டில் பாய்கிறது.

## Hindi 'द ' Artifact Removed (Phase 27 HI) — `sft_hi_conv_2` (`hi` | `conversational_continuation` | `controlled_preferred`)
- **Prompt**: `U: सप्ताह में कितने दिन होते हैं? | A: एक सप्ताह में सात दिन होते हैं।<|eos|> | U: फिर दो सप्ताहों में कुल कितने दिन होंगे? | A: `
- **Expected Answers**: `['14', 'चौदह']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=True`): (System) / Updates : / आपको चोट में सात दिन या किसी एक माह को बेचा सकते हैं। / मालिये : फिर एक हानि तनाव है। / कितने दिन :- / श्री राम की सतह से चली जाती हैं। सप्ताह के लिए दिन, चट्टी के सात साल तक भाई जाते हैं। यह च
- **sft_v1** (`tok=80`, `eos=True`, `auto_hit=False`, `mix=False`): द हमें एक सप्ताह के लिए सप्टाह में है। यह सपात दिन होते हैं। यह मृतक है कि आप सभी स्थानों पर भोजन करने के लिए अपने जीवन को अधिक प्रतिबंधित करना महत्वपूर्ण है, जो किसी भी प्रकार से नहीं हैं, या किंतु आपको बूखने का कोई तरीका कर सकता है।
- **sft_v2_1** (`tok=94`, `eos=True`, `auto_hit=False`, `mix=False`): सप्ताह में सप्ताही तुलना में सवाल है। सपस्ताह में कितने दिन पहले बगल हैं, लेकिन वे चिंता और हमें एक सेवाएं हैं जो उससे सपाई करने की सिफारिश करते हैं। सावधानी की सतह से कम से कम समय के लिए मछली आकर जंगलों का तेल खुद को नष्ट करेंगे।

## Partial Concept Retrieval + Final-Answer Mimicry (Phase 27 EN) — `sft_en_qa_2` (`en` | `question_answering` | `controlled_preferred`)
- **Prompt**: `U: What gas do green plants absorb from the air during photosynthesis? | A: `
- **Expected Answers**: `['carbon dioxide', 'co2']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=False`): (DO) / Building is a 'high-fall' (and the database) of the sun (or faster than the air is in a dark green or white-green space). This is called the 'blacker' -glacking' 'pinter', the water and snowflower. In some cases, there are several other animals that can
- **sft_v1** (`tok=32`, `eos=True`, `auto_hit=False`, `mix=False`): Friendly sunny bears are often referred to as bone, but most of the sun is the sun's oceans.
- **sft_v2_1** (`tok=35`, `eos=True`, `auto_hit=True`, `mix=False`): Friendly green plants are produced by carbon dioxide. This means the gas is a vast quantity of carbon dolphic and water.

## Tamil Quiz & Tirukkural Boilerplate Eliminated (New-160 TA) — `p35_ta_ctx_3` (`ta` | `contextual_reasoning` | `controlled_preferred`)
- **Prompt**: `U: சூழல்: பலத்த காற்று வீசியதால் தோட்டத்தில் இருந்த வாழை மரம் சாய்ந்தது. வாழை மரம் சாயக் காரணம் என்ன? | A: `
- **Expected Answers**: `['காற்று', 'பலத்த காற்று']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=True`, `mix=False`): "அவர் காற்று வீசிய சாயமடைந்தவர்களை சரி, நீர் இருக்கு. ! / புராணத்தில் ஒரு தவறான காற்றுக்கொள்ளும் வண்ணம். நம்முடன் நேர்ந்திருக்கிறார், அவருடைய கொள்வதற்காகக் காரணத்தால் போய்விட்டது. இதற்கு இக்குத் தரையில் ஒரு சில மாதங்களுக்கு முன்பு சீரான வேதமாக இருந்தது. "ஆனால்
- **sft_v1** (`tok=96`, `eos=False`, `auto_hit=True`, `mix=False`): விடை: காற்று வீசியதால் இழைய நெறிமுறையாக இருந்த வாழை மரம். / தென் பெண், துன்பநிலையில் சென்று குளிர்ந்தது. / என்னும் குறளே கொடுக்கப்பட்டுள்ள வார்த்தைகளிலிருந்து பெறப்பட்டுள்ள பொருள் மு. வரதராசனார் அவர்கள் எழுதிய உரையிலிருந்து எடுக்கப்பட்டது. திருக்குறளுக்கு வேறு சில அறிஞர்கள
- **sft_v2_1** (`tok=52`, `eos=True`, `auto_hit=True`, `mix=False`): சாயக் காரணம் உதயோகிக்காத இழந்தவர்களை சாய், நீர் எனக்குத் தாழ்த்து நின்று காற்று வீசியதால் தோட்டத்தில் எடுத்து மாலையில் சாய்ந்தது.

## Valid Partial Instruction Following Improvement (New-160 HI) — `p35_hi_inst_2` (`hi` | `instruction_following` | `controlled_preferred`)
- **Prompt**: `U: सड़क पर साइकिल चलाते समय ध्यान रखने योग्य दो नियम लिखिए। | A: `
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=None`, `mix=False`): (डॉ.स.02) / नौना का मायने वाला फास्टिक वायरल हो जाता है। यह भी कहा जाता है कि एक खबरों में मायनी - सबसे बड़ी और तुलसी में कम होता है। /  / ऐसा चित्रित प्रक्रिया के रूप में इस तरह की कठोरता से सड़क पर रोकता हुआ है। वहाँ के अंदर हाईकोर्ट
- **sft_v1** (`tok=20`, `eos=True`, `auto_hit=None`, `mix=False`): क्या यह बताने योग्य हैं कि हमें क्या आपके लिए कुछ नहीं है।
- **sft_v2_1** (`tok=23`, `eos=True`, `auto_hit=None`, `mix=False`): सड़क पर साइकिल चलाते समय ध्यान रखें और गति को कम करना चाहिए।

## Multi-Turn Causal Carryover Partial Improvement (New-160 TA) — `p35_ta_mt_4` (`ta` | `multi_turn_dialogue` | `controlled_preferred`)
- **Prompt**: `U: தேன் எவ்வாறு கெட்டுப்போகாமல் பல நாட்கள் தாங்குகிறது? | A: தேனில் ஈரப்பதம் மிகவும் குறைவாக இருப்பதால் பாக்டீரியாக்கள் வளர முடிவதில்லை.<|eos|> | U: அதில் தண்ணீர் கலந்தால் ஏன் விரைவில் கெட்டுப்போக வாய்ப்புள்ளது? | A: `
- **Expected Answers**: `['ஈரப்பதம்', 'பாக்டீரியா', 'நீர்']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=True`, `mix=False`): + 2: தேனில் இருந்து வேலை, ஆச்சரியா மற்றும் சான்றுகளின் மூலம் கெட்டுப்போகம் செய்யப்படும். / தண்ணீர் கலந்தால் ஏன் விரைவில் உள்ள வைக்கப்படுகிறது. / உண்மையானது ஒரு சில ஆண்டுகளில் ஒரு பாக்டீரியாக்கள் பாவிப்பது. இது தள்ளுபடி பாக்ஸி (பாக்ஸ்) ஆக்சைட்ரிக் - மின்காந்த
- **sft_v1** (`tok=96`, `eos=False`, `auto_hit=True`, `mix=False`): நீங்கள் மற்றும் தேனில் ஈரப்பதம் ஆகும். /  / அறிவுகளின் மூலம் கெட்டுப்போகம் என்பது தாங்குவது மிகச் சிறந்த நிபுணர், ஆனால் ஒரு பகுதியை உருவாக்குகிறது, மேலும் அவை உண்டு. / ஒரு மருந்துகள், தாழ் பாக்டீரியாக்கள் உள்ளன, / இயற்கை நீக்கம் (பால் ஏன்) கொண்டது போன்றவை. / ஏனில் கன
- **sft_v2_1** (`tok=45`, `eos=True`, `auto_hit=True`, `mix=False`): நீங்கள் மற்றும் உங்கள் அச்சிடும் ஆலோசனைகள், சங்கங்களில் நம் கெட்டுப்போகம் போன்ற தண்ணீர் கலந்தால் பாக்டீரியாக்கள் வளர முடியும்.

## Cross-Script Intrusion Failure — Telugu Chars Inside Hindi (New-160 HI) — `p35_hi_fact_6` (`hi` | `factual_qa` | `controlled_preferred`)
- **Prompt**: `U: धान की कटाई किस मुख्य मौसम के बाद शरद ऋतु में की जाती है? | A: `
- **Expected Answers**: `['मानसून', 'वर्षा', 'खरीफ']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=False`): 'पुत्र' के अनुसार एक बार फिर कोई भी नहीं है। / यह भी न्यूज की कटाई किसानों से रसात का सा बढा सावधानी रखने वाले को कटाया जा सकता है? / शरद ऋतु के अनुसार, प्यारिक, रसायन आदि इस दिन कटाए गए हैं? / तथा कृपया, शरद कृपा, अखिल
- **sft_v1** (`tok=70`, `eos=True`, `auto_hit=False`, `mix=False`): गौरतलब है कि, शरद ऋतु में की जाती है। शरार को पसंद करते हैं और शरस को तट पर बिताने के लिए एक रोकने का काम करती है, जबकि शरम खान के रूप में शरभूमि में बिताया जाता है।
- **sft_v2_1** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=True`): गौरतलब है कि, गौरतామి, बर्फबाड़ी, रेशियलाल, लागू, लोहा, तट पर बर्फ से सड़कों की गहराई होती है। यह एक छोटे कटाई के रूप में जाना जाता है, जिसे अपने बर्फ का उपयोग किया जाता है। इसके अतिरिक्त चेहरे को अपने परिवार के साथ शरद ऋतु में दी जाती है और इसका निर्माण

## Telugu 'శీర్షిక:' Leak & New 'Final answer:' Cross-Lingual Leak (New-160 TE) — `p35_te_arith_5` (`te` | `arithmetic_comparison` | `controlled_preferred`)
- **Prompt**: `U: ఈ మూడింటిలో ఏ సంఖ్య చిన్నది: 712, 698, 705? | A: `
- **Expected Answers**: `['698']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=True`): "No, iPad, I’m in the ‘British Handbook’. / Last week, the Nile Catalogue. / Costed Online version of the NRA Women. / A: Dialogue (Note: Note: An Introduction to Botanics), See. / Following the latest updates on Google News and stay updated
- **sft_v1** (`tok=6`, `eos=True`, `auto_hit=False`, `mix=False`): 188, 106
- **sft_v2_1** (`tok=26`, `eos=True`, `auto_hit=False`, `mix=True`): ఈ మూడింటిలో 411, 88 × 3 = 43. / Final answer: 75

## Telugu 'శీర్షిక:' + Greedy Quote Loop Failure (New-160 TE) — `p35_te_conv_4` (`te` | `short_conversational` | `greedy`)
- **Prompt**: `U: ధన్యవాదాలు! మీ సమాధానం చాలా స్పష్టంగా ఉంది. | A: `
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=None`, `mix=False`): "మా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా నా న
- **sft_v1** (`tok=96`, `eos=False`, `auto_hit=None`, `mix=False`): భారతదేశంలో ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు, ధన్యవాదాలు,
- **sft_v2_1** (`tok=96`, `eos=False`, `auto_hit=None`, `mix=False`): శీర్షిక: 'పద్యం'  /  /  ‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘

## Arithmetic Hallucination Across Both SFT Models (New-160 EN) — `p35_en_arith_2` (`en` | `arithmetic_comparison` | `controlled_preferred`)
- **Prompt**: `U: A baker puts 6 muffins into each box. How many muffins are in 9 full boxes? | A: `
- **Expected Answers**: `['54']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=False`): (c) Open a baker? / First, the grammatical boxes have no dimensions that you want to find out about how long you want. The boxes are in front of a box or boxes, and if you have a “popular box” but they have the same as it is. The shooter can see a boxing, so it will be easy to see this on your own baker
- **sft_v1** (`tok=74`, `eos=True`, `auto_hit=False`, `mix=False`): Baker puts 6 muffins into each box as it gets 5 muffin (from 9 muffels). The other is the same as the hub. The first place the same in that boxes have a few tips, which can be used to be used for in the dataset and use items.
- **sft_v2_1** (`tok=56`, `eos=True`, `auto_hit=False`, `mix=False`): Baker puts 6 muffins into a pipeline and 5 muffin (from 98-20 m). / There are 1 fruits in each box that will keep in 10 minutes (Final answer: 4).

## Multi-Turn Arithmetic Failure & CoT Format Mimicry (New-160 EN) — `p35_en_mt_1` (`en` | `multi_turn_dialogue` | `controlled_preferred`)
- **Prompt**: `U: I am packing snacks for a school picnic: 14 bananas and 9 oranges. | A: That sounds great! You have 23 pieces of fruit packed so far.<|eos|> | U: Wait, I added 5 pears to the basket. How many fruits do I have now? | A: `
- **Expected Answers**: `['28']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=False`): "Create (December 2013) / Myth: I’ve got me in a garden in the classroom. I was just a few minutes ago, but I am sure they were very happier to get the same. I could have all these fruits so far. We were just a tough to go. I can’t be seen as he has not been around in the school, but they didn’t want the s
- **sft_v1** (`tok=75`, `eos=True`, `auto_hit=False`, `mix=False`): Akay, I'll say that the mirrors do not have their own and their own iconic piece of fruit packed so far. / Here are some examples of mirroring tickens of fruits: 1.61.02.003.03.504.2003
- **sft_v2_1** (`tok=73`, `eos=True`, `auto_hit=False`, `mix=False`): Aknow meant, I'm not sure about getting them to the picnic. I have to go for a school picNeit. / So I would like to do is that you're not sure whether you want to me, and I'd want to be good enough but I'll need to get them.

## Greedy Direct Entity Answer vs Degenerate Loop (Phase 27 TE) — `sft_te_conv_1` (`te` | `conversational_continuation` | `greedy`)
- **Prompt**: `U: ఆంధ్రప్రదేశ్‌లో ప్రవహించే రెండు పెద్ద నదుల పేర్లు చెప్పండి. | A: గోదావరి మరియు కృష్ణా నదులు ఆంధ్రప్రదేశ్‌లో ప్రవహించే రెండు పెద్ద నదులు.<|eos|> | U: వాటిలో ఏ నది దక్షిణ గంగగా ప్రసిద్ధి చెందింది? | A: `
- **Expected Answers**: `['గోదావరి']`
- **pretrained_v0_2** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=True`): "అనంతపురం" / A: "అనంతపురం" / A: "అనంతపురం" / A: "అనంతపురం" / A: "అనంతపురం" / A: "అనంతపురం" / A: "అనంతపురం" / A: "అనంతపురం" / A: "అనంతపురం" / 
- **sft_v1** (`tok=5`, `eos=True`, `auto_hit=True`, `mix=False`): గోదావరి
- **sft_v2_1** (`tok=96`, `eos=False`, `auto_hit=False`, `mix=False`): ఇది నదులు. / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా: / ఉదా:
