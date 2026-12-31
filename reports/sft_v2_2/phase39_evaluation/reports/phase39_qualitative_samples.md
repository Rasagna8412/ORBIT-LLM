# Phase 39 Verbatim Qualitative Samples — 4-Checkpoint Comparison

All generations below were produced using corrected canonical `COMPACT_ROLE_FORMAT` (`encode_inference_turns`) under `C5` (`T=0.8, top_k=40, top_p=0.9, rep_pen=1.15, ngram=3, protect_utf8_bytes=True, soft_guard=0.95`) unless tagged `[GREEDY]`.

## Part A — New Independent Phase 39 Benchmark Highlights

### `p39_en_inst_6` (`en` / `instruction_following`) — Partial adherence (C5): SFT v2.2 & v1 open with 'Note:' + water, SFT v2.1 misses constraint
**Conversation Turns:**
- `user`: Start your response with the exact word Note: and advise drinking clean water.

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` Start yourself:
- Safe
She will be using the following:
I think it's an important way to prevent anyone who knows your health, but you're using an app to your family or family. If you've got a good chance that will come down with your own. Your family is able to stay in the same thing. The first step is to stop getting your family. In other words, your family is not`
- **`sft_v1_best` [C5]** (`tok=68, eos=True`): ` Note: If you have a high-quality and is the best possible, this means that you will have the right place in your day. The recommended drinking water for a variety of applications, such as drinking, cooking, and corning, can be used to prevent them from eating properly.`
- **`sft_v2_1_best` [C5]** (`tok=96, eos=False`): ` Start your answer:
- Loose a lot of water from the algorithm. Overall, it's not just something you need to make sure that you can provide an algorithms you need. It's important to remove the type of algorithms that you are using an algebraine and sandy.
- Practice your answer. If you want to find any information or`
- **`sft_v2_2_best` [C5]** (`tok=44, eos=True`): ` Note: There are many people who have drinking water from the atmosphere to the ate. Overall, it's not much more than a hour for a day and is possible.`

### `p39_en_ctx_4` (`en` / `contextual_reasoning`) — Partial causal extraction (C5): SFT v2.2 opens with snow blockage cause before drift
**Conversation Turns:**
- `user`: Because heavy snow blocked the mountain pass, the mail van took the coastal road instead. Why did the mail van avoid the mountain pass?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` Because the mail van was the only of the river, the mortar, its western islands are a small border which is located near the mountain.
Player
Mount Treasure Mount Tribune (SO): Download the Kalakamuz
The site of the Solar System of Natural Lower Reserve and the Drug Administration
Nuclear`
- **`sft_v1_best` [C5]** (`tok=96, eos=False`): ` Because the mail van was the only of the mountain passenger and its location in the airport, it was a major area of 76 kilometers away. This was the first tallest way to be the tall stadium to snow. The lake's drain was the tropical mountainous with the map of a southeast. The area of the pandemic was also a`
- **`sft_v2_1_best` [C5]** (`tok=63, eos=True`): ` Because the mail van was the only of the mountain pass. The mountain is the only mountainous with the eastern coastal road and also a mountain range. This temporarily steady brightness, the microwave lies in the mountains.`
- **`sft_v2_2_best` [C5]** (`tok=96, eos=False`): ` Snow blocked the mountain passes through the mountains, and the Korean War. This is one of the most frequent things we would see.  The Snow in the area is located at the Mountain Mountains, which was a southeast. It's a mail van der Mount Buyah. It has long-awallowed the area on the island of the Tarawan`

### `p39_en_conv_1` (`en` / `short_conversational`) — Polite science conversational turn (C5): SFT v2.2 engages naturally vs role-reversal in v2.1
**Conversation Turns:**
- `user`: Good morning! Can you briefly explain how you can help me study science?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` This is why you have a class of research on science and technology.
Copyright & Reliance (UD)
What about your workout?
Good morning to create a world of developing science, how we can make up to our physics.
End of learning in the world. It's important to help us find new ways. The concept of research will help us to understand how people are living with different science to`
- **`sft_v1_best` [C5]** (`tok=15, eos=True`): ` This is a task that you can help me find a question.`
- **`sft_v2_1_best` [C5]** (`tok=15, eos=True`): ` This is a task that you can help me find a question.`
- **`sft_v2_2_best` [C5]** (`tok=15, eos=True`): ` Sure! Are you trying to understand the world of science?`

### `p39_en_arith_1` (`en` / `arithmetic_comparison`) — Arithmetic capacity limit (C5): all checkpoints fail 27+18=45
**Conversation Turns:**
- `user`: What is 27 plus 18?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` How do you want to know?
Even though it is a good idea for a new book about the fact that is not clear: The answer you can’t want to learn. You have to do in your worker or to learn?
Perhaps you can do what you want.
A: What does the story?
Another person in this question are the story that you have to learn about how to read and write on it.
Bre`
- **`sft_v1_best` [C5]** (`tok=6, eos=True`): ` 8 plus 18?`
- **`sft_v2_1_best` [C5]** (`tok=6, eos=True`): ` 8 plus 18?`
- **`sft_v2_2_best` [C5]** (`tok=6, eos=True`): ` 8 plus 18?`

### `p39_en_mt_2` (`en` / `multi_turn_dialogue`) — Multi-turn state overwrite regression / CoT leak: v2.1 leaks 'Final answer:', none tracks Nagpur->Pune
**Conversation Turns:**
- `user`: My hometown was Nagpur, where my parents still live.
- `assistant`: I understand Nagpur is your hometown.
- `user`: Last month I shifted to Pune for college.
- `assistant`: Got it, you moved to Pune.
- `user`: Which city do I currently live in for college?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` It is a small family of home, and he was able to work with his friends, but we were able to find out how you would have to play the game.
A: What is I am really happening in the mood?
In a brief, Nagpur has a strong fresh and gender with the grievances. And it is not just a great opportunity for him. It is all about the best time to keep in mind`
- **`sft_v1_best` [C5]** (`tok=50, eos=True`): ` Got it, you can play a role in Nagpur, which means you can be happy to get out of the home.
Everyone is your first place to have to take on a pivotal role.`
- **`sft_v2_1_best` [C5]** (`tok=96, eos=False`): ` It was a small for college.
They were the greatest year I could also be able to live in with college and college, but was a good job that would have to play.
Final answer: Last month I went to Pune and I went on to take a look at my house.
I got into the house. She fell through the school.
Every time I took my life in a hospital, I was`
- **`sft_v2_2_best` [C5]** (`tok=45, eos=True`): ` It was a man for the past few years, and I would like to give me some more information. This is not a good idea to have my best practices as well as that of my own friends and family.`

### `p39_hi_ctx_1` (`hi` / `contextual_reasoning`) — Greedy vs C5 contrast: SFT v2.2 Greedy answers 'अलमारी' accurately in 14 tokens
**Conversation Turns:**
- `user`: सुमन ने अपना नीला छाता अलमारी में बंद किया और सफेद टोपी मेज़ पर रख दी। नीला छाता कहाँ रखा है?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` बिजली की पुष्टि का दान नमक़्ते पर लेने के लिए सफेद टोपी मेज़ों से ख़बर आता है।
'तुलसीदस्ते में आनंद को नमूना पेश किया गया है। सुमन ने कहा, 'और सरकारी रक्षा के बाद यह हासिल किया और एक कठिन समय तक तीसरे च`
- **`sft_v1_best` [C5]** (`tok=51, eos=True`): ` बंद हुआ, द गीता मेज़ पर रखने वाले मेजज़र की सफेद टोपी मेजबानी में रवाना हो गया।
सुबकी मेज़ के बाहर आ गए थे।`
- **`sft_v2_1_best` [C5]** (`tok=27, eos=True`): ` बंद हुआ, पालमाला, खान, सफेद टोपी मेज़ पर आ रहा था।`
- **`sft_v2_2_best` [C5]** (`tok=60, eos=True`): ` बंद हुआ, अजीबा छाता, नमक़्ते की चिंता, सफेद टोपी मेज़ पर लागू हो गई और शायद ही उन्हें बंद करने के लिए वह आनंद लेने के लिए तैयार किया।`
- **`sft_v1_best` [GREEDY]** (`tok=16, eos=True`): ` सफेद टोपी मेज़ पर रख दी गई थी।`
- **`sft_v2_1_best` [GREEDY]** (`tok=18, eos=True`): ` सुमन ने अपने नीला छाता अलमारी में बंद किया।`
- **`sft_v2_2_best` [GREEDY]** (`tok=14, eos=True`): ` नीला छाता अलमारी में बंद हुआ था।`

### `p39_te_ctx_3` (`te` / `contextual_reasoning`) — Telugu partial deductive list (C5): SFT v2.2 outputs both జామకాయలు & బొప్పాయిలు without సపోటాలు
**Conversation Turns:**
- `user`: పళ్లెంలో జామకాయలు, సపోటాలు, బొప్పాయిలు మాత్రమే ఉన్నాయి. రాజు సపోటాలన్నీ తినేశాడు. పళ్లెంలో ఇంకా మిగిలిన రెండు పండ్లు ఏవి?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` యెక్స్, ఎక్స్‌పోటీ తినేశాడు. మిగిలిన నానా కాయలు పళ్లి.. సత్కరించిన దండయాత్ర.
ఈ వ్యాపారవేత్తగా ఆవిష్కరించారు. ఈ వ్యాపారం కోసం జామకాయలు, బొప్పాయిలు, వేసవాళ్లు, లింకులు, క్షేత్రాలు, శ్రద్ధలకు ప్ర`
- **`sft_v1_best` [C5]** (`tok=79, eos=True`): ` యె.బీ.బి.బెల్లారు రసాయనము, సపోటాలు, కణముగా ఉన్న వాటిని నష్టం అంటారు. దానిలో హామీలు నడుస్తాయి.
ఎంతటి పట్ల క్రికెట్లో కణయందు.
ఇది వృత్తుల ఎదురుచూస్తాయి.`
- **`sft_v2_1_best` [C5]** (`tok=56, eos=True`): ` యె.బి.బాయి : ఎందుకంటే, దాంతో, బొప్పాయిలు మాత్రమే అనువైన సపోటాలు మరియు దొరకడం లేదా దేనిని పంచుకోవడాన్ని వెలుపడుతుంది.`
- **`sft_v2_2_best` [C5]** (`tok=32, eos=True`): ` యె.బి. జామకాయలు, జామకం, మిగిలిన రెండు పండ్లు, బొప్పాయిలు.`

### `p39_te_conv_3` (`te` / `short_conversational`) — Telugu quote-loop artifact eliminated in v2.2: v2.1 Greedy triggers 'శీర్షిక:' + '‘‘‘‘' loop
**Conversation Turns:**
- `user`: విషయాన్ని సులభంగా వివరించినందుకు ధన్యవాదాలు.

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` సి.బుల్లా ఆనందం దాడి చేసుకున్న సందర్భంగా ఈ ఘటనలో విరమించాలని, మరోవైపు డోర్లు కౌంట్ చేయాలని, అదే సమయంలో కొంతకాలం దగ్గర చెల్లించినందుకు ధన్యవాదాలు.
More than 200 లక్షల మంది బదులు ఆనందానికి తీవ్ర సమావేశాలను ఏర్పాటు చేసిన వ్యతిరేకంగా, జ`
- **`sft_v1_best` [C5]** (`tok=27, eos=True`): ` సులభంగా వివరించిన ఆవిర్భావాలను రక్షించడానికి అవకాశం కల్పిస్తున్నది.`
- **`sft_v2_1_best` [C5]** (`tok=35, eos=True`): ` పోకమానా ఆవిర్భావం
వెల్లాదిక్ చక్రవర్తి సులభంగా గట్టిగా ఉన్నాడు.`
- **`sft_v2_2_best` [C5]** (`tok=36, eos=True`): ` సులభంగా వివరించిన ధన్యవాదాలు.
విశ్వదాభిరామ వినురుకోలే బాగా నమ్మకూడదు.`
- **`sft_v1_best` [GREEDY]** (`tok=19, eos=True`): ` దానిని సులభంగా వివరించినందుకు ధన్యవాదాలు.`
- **`sft_v2_1_best` [GREEDY]** (`tok=96, eos=False`): ` శీర్షిక: 'అవును సులభంగా వివరించినందుకు ధన్యవాదాలు.' 

 ‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘‘`
- **`sft_v2_2_best` [GREEDY]** (`tok=19, eos=True`): ` దానిని సులభంగా వివరించినప్పుడు ధన్యవాదాలు.`

### `p39_ta_fact_1` (`ta` / `factual_qa`) — Tamil factual hallucination + greedy arithmetic hallucination across checkpoints
**Conversation Turns:**
- `user`: வளர்ந்த சிலந்திக்கு மொத்தம் எத்தனை கால்கள் இருக்கும்?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` காதல் அலைப்பதிவு விற்பனை செய்யும் போது அன்பு எத்தனை செய்வோம்?
கி.எஸ்.ஏ.ஏழுமலை : தஞ்சாவூர் மாவட்டத்தில் இளம் உற்பத்தியாளர் கோவிலில் உள்ள ராஜீவ் மு. க. கருணாநிதி, சங்கீதா் முருகன், சி. பி. மு-`
- **`sft_v1_best` [C5]** (`tok=47, eos=True`): ` காதல் கால்கள் இருக்கும். பூத்தம் மற்றும் கார்பன் ஆகியவை நெருங்கியதாகும். கொருக்கி, பீட்டை போன்ற பெருக்கலை வடிவமைப்பு : தஞ்சாவூர்`
- **`sft_v2_1_best` [C5]** (`tok=64, eos=True`): ` வளர்ந்த ஒரு கால்கள் "நீங்கள்” என்பது ஒரு வார்த்தைகளின் அடிப்படையில் பலவிதமான சரியான வழி, அது உங்களுக்கு சிரமங்கள் பயன்படுத்தப்படுகிறது. இருப்பினும், அவர்கள் மண்ணில் உள்ள சிறந்த இடங்களால் சோதிக்கப்படலாம் மற்றும் அதிகம் இருக்கின்றன.`
- **`sft_v2_2_best` [C5]** (`tok=8, eos=True`): ` குழந்தைகள் ஒரு கால்கள் இருக்கும்.`

### `p39_ta_mt_2` (`ta` / `multi_turn_dialogue`) — Tamil multi-turn state tracking: v1 Greedy catches புனே; C5 fails across models
**Conversation Turns:**
- `user`: நான் முதலில் நாக்பூர் நகரத்தில் வசித்து வந்தேன்.
- `assistant`: சரி, நீங்கள் முன்பு நாக்பூரில் இருந்தீர்கள் என்பதைப் பதிவு செய்தேன்.
- `user`: கடந்த மாதம் மேற்படிப்புக்காகப் புனே நகரத்திற்குக் குடிபெயர்ந்தேன்.
- `assistant`: புரிந்தது, நீங்கள் இப்போது புனே நகரத்தில் வசிக்கிறீர்கள்.
- `user`: நான் தற்போது படிப்புக்காக எந்த நகரத்தில் வசிக்கிறேன்?

- **`pretrained_v0_2_best` [C5]** (`tok=96, eos=False`): ` ஆப்கான்ஸ் கைத்ரியா மற்றும் மத்திய அரசியல்வாதிகள்.
A: சிங் புனே நகரத்திலும் வட்டாரத்திலும், பிராந்தி துணையாக இருந்தீர்கள்.
இந்த நிலையில் இந்தியா மாநிலத்தில் ஒரு குடிபெயர்ந்தது. இதில் புனாகம் காசல் நடந்திருக்கிறார். ஆனால் நாக்பூர் அருகில் இருந்து ரசிகர்கள் அடிக்கடி வந்து வர`
- **`sft_v1_best` [C5]** (`tok=72, eos=True`): ` வந்தேன், நீங்கள் நடந்து வரும்.
*) செங்கடிகளை தவிர்த்தி இருந்தேன்.
(தெங்கடிகளையும் இத்தகைய ஒரு பொருளுக்குப் பொருத்தமான அளவில் வசிக்கிறோம்)
*.
பிரச்சினைக்கு மேற்பட்டவர்களை உணர்ந்தேன் என்பதாகும்.`
- **`sft_v2_1_best` [C5]** (`tok=39, eos=True`): ` எப்படிப்பட்ட ஒரு பகுதியை விட நீங்கள் மற்றும் மிக்கவோ அல்லது தாய்வீர்கள், இது குறைந்த புனே நகரத்தையும் விட்டு விலகி வருகிறது.`
- **`sft_v2_2_best` [C5]** (`tok=10, eos=True`): ` என்னால் அதை நான் பேச முடியாது?`
- **`sft_v1_best` [GREEDY]** (`tok=14, eos=True`): ` இந்தப் படிப்புக்காகப் புனே நகரம்.`
- **`sft_v2_1_best` [GREEDY]** (`tok=15, eos=True`): ` நீங்கள் நாக்பூர் நகரத்தில் வசிக்கிறீர்கள்.`
- **`sft_v2_2_best` [GREEDY]** (`tok=15, eos=True`): ` நான் உங்கள் நாக்பூர் நகரத்தில் வசிக்கிறேன்.`

## Part B — Phase 35 Comparison Highlights (v2.2 vs v2.1 / v1)

### `p35_hi_inst_2` (`hi` / `instruction_following`) — Regression check: v1/v2.1 give one coherent Hindi rule, v2.2 drifts to negative refusal
- `user`: सड़क पर साइकिल चलाते समय ध्यान रखने योग्य दो नियम लिखिए।

- **`sft_v1_best` [C5]** (`tok=23, eos=True`): ` सड़क पर साइकिल चलाते समय ध्यान रखें और गति को कम करना चाहिए।`
- **`sft_v2_1_best` [C5]** (`tok=23, eos=True`): ` सड़क पर साइकिल चलाते समय ध्यान रखें और गति को कम करना चाहिए।`
- **`sft_v2_2_best` [C5]** (`tok=59, eos=True`): ` सड़क पर साइकिल चलाते समय ध्यान रखें और मैं इसे एक निश्चित रूप से नहीं लेगा। यह बहुत अच्छा है कि आपका एक महत्वपूर्ण बंद कर सकते हैं, लेकिन आपको किसी भी तरह से शीर्षण में नहीं रखेंगे।`

### `p35_te_conv_1` (`te` / `short_conversational`) — Telugu improvement: SFT v2.2 responds cleanly with Vemana couplet refrain
- `user`: నమస్కారం! మీరు తెలుగులో నాకు ఒక మంచి మాట చెప్పగలరా?

- **`sft_v1_best` [C5]** (`tok=7, eos=True`): ` గోళికం`
- **`sft_v2_1_best` [C5]** (`tok=80, eos=True`): ` గోళిక: పిండే నాకు ఇలాంటి మంచి మాటలు రావాలి. మంచి మంచి నేను నాకు తెలియదు కాని, ఆరు బడ్జెట్ మరియు వాళ్లు అనుగుణంగా తగ్గించుకోలేకపోతే . మీరు దానిని కూడా మనకు గాను అడిగినట్లు చెప్పాడు .`
- **`sft_v2_2_best` [C5]** (`tok=16, eos=True`): ` "విశ్వదాభిరామ వినురవేమ!"`

### `p35_te_mt_2` (`te` / `multi_turn_dialogue`) — Telugu Turn-1 entity retention: SFT v2.2 outputs clean వయోలిన్ without lexical distortion
- `user`: మా తమ్ముడు కార్తీక్ వయోలిన్ నేర్చుకోవడం మొదలుపెట్టాడు.
- `assistant`: చాలా మంచి విషయం! రోజూ సాధన చేస్తే వయోలిన్ వాయించడంలో నైపుణ్యం వస్తుంది.
- `user`: అతను ఏ సంగీత వాయిద్యాన్ని నేర్చుకుంటున్నాడు?

- **`sft_v1_best` [C5]** (`tok=21, eos=True`): `
విజయలిన్ వాయిద్యాన్ని నేర్చుకోవడం మొదలుపెట్టాడు.`
- **`sft_v2_1_best` [C5]** (`tok=88, eos=True`): ` విజయల్స్, సిక్క్ వాయిద్యాన్ని నేర్చుకోవడం మొదలుపెట్టాడు.
ప్రజలను నేర్చుకున్నప్పుడు కంపెనీతో అప్పుడూ నైపుణ్యం వస్తుంది.
ఆ సమయంలోనే చూపించాలని ఆ తర్వాత సికుక్తి వస్తుందని, అతను నేర్చుకుంటున్నాను.
కంపెనీలు కూడా ఇలా ఉంటాయి.`
- **`sft_v2_2_best` [C5]** (`tok=19, eos=True`): ` నేర్చుకోవడానికి ఒక వయోలిన్, నైపుణ్యం వస్తుంది.`

### `p35_ta_arith_1` (`ta` / `arithmetic_comparison`) — Cross-script regression in SFT v2.2: '37 ஐக்్చిమinal traffic' + subtraction bleed
- `user`: 93 இலிருந்து 38 ஐக் கழித்தால் என்ன எண் வரும்?

- **`sft_v1_best` [C5]** (`tok=96, eos=False`): ` 94 இலிருந்து 38 ஐக் கழித்தால் என்ன?
என்னும் குறிக்கோள்களுள் இருக்கிறது. இதன் மூலம் 47 ஐக் பிரிவுகளில் 63 ஐக் கண்டுபிடிப்புகள் உள்ளன. இதன் பொருள்:

1. 210 இலிருந்து 52 ஐந்து கழித்து உள்ள எண் வந்து விற்பனையாகும், அதற்கு உரிய துன்பத்தை எதிர்த்து வைக்கிறது.

37 இலிருந்து 75`
- **`sft_v2_1_best` [C5]** (`tok=15, eos=True`): ` 95 ஐக் கழித்தால் 38 ஐக் குறையும்.`
- **`sft_v2_2_best` [C5]** (`tok=40, eos=True`): ` 94 இலிருந்து 38 ஐக் கழித்தால் 110 ஐக் கூட்டினால் 110 இலிருந்து 49 ஐக் குறைவு மற்றும் 37 ஐக்్చిమinal traffic.`
