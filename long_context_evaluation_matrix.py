import torch
import time
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from dynamic_kv_cache import DynamicKVCacheManager
import re
from rouge_score import rouge_scorer
from bert_score import score as bert_score
import numpy as np
from collections import defaultdict
import math
from collections import Counter

def clean_text(text):
    """Clean and normalize text for comparison"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)  # Remove punctuation
    text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
    return text.strip()

def calculate_similarity(text1, text2):
    """Calculate similarity between two texts using simple word overlap"""
    words1 = set(clean_text(text1).split())
    words2 = set(clean_text(text2).split())
    
    if not words1 or not words2:
        return 0.0
        
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union)

def calculate_rouge(generated_text, reference_text):
    """Calculate ROUGE scores between generated and reference text"""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference_text, generated_text)
    
    return {
        'rouge1': scores['rouge1'].fmeasure,
        'rouge2': scores['rouge2'].fmeasure,
        'rougeL': scores['rougeL'].fmeasure
    }

def calculate_bleu(candidate, reference, max_n=4):
    """
    Calculate BLEU score between candidate and reference text
    candidate: generated text (string)
    reference: reference text (string)
    max_n: maximum n-gram order to consider
    """
    # Tokenize
    candidate_tokens = candidate.lower().split()
    reference_tokens = reference.lower().split()
    
    # Brevity penalty
    c = len(candidate_tokens)
    r = len(reference_tokens)
    brevity_penalty = 1.0 if c > r else math.exp(1 - r / c) if c > 0 else 0.0
    
    # Calculate precision for each n-gram order
    precisions = []
    for n in range(1, max_n + 1):
        # Get n-grams for candidate and reference
        candidate_ngrams = get_ngrams(candidate_tokens, n)
        reference_ngrams = get_ngrams(reference_tokens, n)
        
        if not candidate_ngrams:
            precisions.append(0.0)
            continue
            
        # Count matches
        match_count = 0
        for ngram in candidate_ngrams:
            if ngram in reference_ngrams:
                match_count += 1
                # Remove the matched n-gram to avoid double counting
                reference_ngrams.remove(ngram)
        
        precisions.append(match_count / len(candidate_ngrams))
    
    # Geometric mean of precisions
    if all(p == 0 for p in precisions):
        return 0.0
    
    # Calculate geometric mean, ignoring zeros
    log_precision_sum = 0
    count = 0
    for p in precisions:
        if p > 0:
            log_precision_sum += math.log(p)
            count += 1
    
    if count == 0:
        return 0.0
    
    geometric_mean = math.exp(log_precision_sum / count)
    
    return brevity_penalty * geometric_mean

def get_ngrams(tokens, n):
    """Get all n-grams from a list of tokens"""
    return [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

def calculate_bertscore(generated_text, reference_text):
    """Calculate BERTScore between generated and reference text"""
    P, R, F1 = bert_score([generated_text], [reference_text], lang="en", verbose=False)
    return {
        'precision': P.mean().item(),
        'recall': R.mean().item(),
        'f1': F1.mean().item()
    }

def calculate_factual_consistency(generated_text, source_text):
    """
    Simple factual consistency check based on entity and claim matching
    This is a simplified version - in practice, you might use more sophisticated methods
    """
    # Extract key numerical facts and entities
    source_numerical = re.findall(r'\b\d+%?\b', source_text)
    source_entities = set(re.findall(r'\b[A-Z][a-z]+\b', source_text))
    
    # Check if generated text contains these facts
    numerical_match = sum(1 for num in source_numerical if num in generated_text) / max(1, len(source_numerical))
    entity_match = sum(1 for entity in source_entities if entity in generated_text) / max(1, len(source_entities))
    
    return (numerical_match + entity_match) / 2

def evaluate_response(generated_text, reference_text, source_text):
    """Comprehensive evaluation of generated text"""
    metrics = {}
    
    # ROUGE scores
    metrics['rouge'] = calculate_rouge(generated_text, reference_text)
    
    # BLEU score
    metrics['bleu'] = calculate_bleu(generated_text, reference_text)
    
    # BERTScore
    metrics['bertscore'] = calculate_bertscore(generated_text, reference_text)
    
    # Factual consistency
    metrics['factual_consistency'] = calculate_factual_consistency(generated_text, source_text)
    
    # Word overlap similarity
    metrics['word_overlap'] = calculate_similarity(generated_text, reference_text)
    
    return metrics

def print_evaluation_metrics(metrics, model_name):
    """Print evaluation metrics in a formatted way"""
    print(f"\n{model_name} EVALUATION METRICS:")
    print("-" * 50)
    print(f"ROUGE-1: {metrics['rouge']['rouge1']:.4f}")
    print(f"ROUGE-2: {metrics['rouge']['rouge2']:.4f}")
    print(f"ROUGE-L: {metrics['rouge']['rougeL']:.4f}")
    print(f"BLEU: {metrics['bleu']:.4f}")
    print(f"BERTScore Precision: {metrics['bertscore']['precision']:.4f}")
    print(f"BERTScore Recall: {metrics['bertscore']['recall']:.4f}")
    print(f"BERTScore F1: {metrics['bertscore']['f1']:.4f}")
    print(f"Factual Consistency: {metrics['factual_consistency']:.4f}")
    print(f"Word Overlap Similarity: {metrics['word_overlap']:.4f}")

def test_long_context_performance():
    """Test with the long medical context prompt"""
    # Load model and tokenizer
    model_name = "google/gemma-3-1b-it"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # Define the long medical prompt
    prompt = """Chapter: "Before these fields were shorn and tilled, Full to the brim our rivers flowed; The melody of waters filled The fresh and boundless wood; And torrents dashed, and rivulets played, And fountains spouted in the shade." BRYANT. Leaving the unsuspecting Heyward and his confiding companions to penetrate still deeper into a forest that contained such treacherous inmates, we must use an author's privilege, and shift the scene a few miles to the westward of the place where we have last seen them. On that day, two men were lingering on the banks of a small but rapid stream, within an hour's journey of the encampment of Webb, like those who awaited the appearance of an absent person, or the approach of some expected event. The vast canopy of woods spread itself to the margin of the river overhanging the water, and shadowing its dark current with a deeper hue. The rays of the sun were beginning to grow less fierce, and the intense heat of the day was lessened, as the cooler vapors of the springs and fountains rose above their leafy beds, and rested in the atmosphere. Still that breathing silence, which marks the drowsy sultriness of an American landscape in July, pervaded the secluded spot, interrupted only by the low voices of the men, the occasional and lazy tap of a woodpecker, the discordant cry of some gaudy jay, or a swelling on the ear, from the dull roar of a distant waterfall. These feeble and broken sounds were, however, too familiar to the foresters, to draw their attention from the more interesting matter of their dialogue. While one of these loiterers showed the red skin and wild accoutrements of a native of the woods, the other exhibited, through the mask of his rude and nearly savage equipments, the brighter, though sunburnt and long-faded complexion of one who might claim descent from a European parentage. The former was seated on the end of a mossy log, in a posture that permitted him to heighten the effect of his earnest language, by the calm but expressive gestures of an Indian engaged in debate. His body, which was nearly naked, presented a terrific emblem of death, drawn in intermingled colors of white and black. His closely shaved head, on which no other hair than the well known and chivalrous scalping tuft[5] was preserved, was without ornament of any kind, with the exception of a solitary eagle's plume, that crossed his crown, and depended over the left shoulder. A tomahawk and scalping-knife, of English manufacture, were in his girdle; while a short military rifle, of that sort with which the policy of the whites armed their savage allies, lay carelessly across his bare and sinewy knee. The expanded chest, full formed limbs, and grave countenance of this warrior, would denote that he had reached the vigor of his days, though no symptoms of decay appeared to have yet weakened his manhood. The frame of the white man, judging by such parts as were not concealed by his clothes, was like that of one who had known hardships and exertion from his earliest youth. His person, though muscular, was rather attenuated than full; but every nerve and muscle appeared strung and indurated by unremitted exposure and toil. He wore a hunting-shirt of forest green, fringed with faded yellow[6], and a summer cap of skins which had been shorn of their fur. He also bore a knife in a girdle of wampum, like that which confined the scanty garments of the Indian, but no tomahawk. His moccasins were ornamented after the gay fashion of the natives, while the only part of his under-dress which appeared below the hunting-frock, was a pair of buckskin leggings, that laced at the sides, and which were gartered above the knees with the sinews of a deer. A pouch and horn completed his personal accoutrements, though a rifle of great length[7], which the theory of the more ingenious whites had taught them was the most dangerous of all fire-arms, leaned against a neighboring sapling. The eye of the hunter, or scout, whichever he might be, was small, quick, keen, and restless, roving while he spoke, on every side of him, as if in quest of game, or distrusting the sudden approach of some lurking enemy. Notwithstanding the symptoms of habitual suspicion, his countenance was not only without guile, but at the moment at which he is introduced, it was charged with an expression of sturdy honesty. "Even your traditions make the case in my favor, Chingachgook," he said, speaking in the tongue which was known to all the natives who formerly inhabited the country between the Hudson and the Potomac, and of which we shall give a free translation for the benefit of the reader; endeavoring, at the same time, to preserve some of the peculiarities, both of the individual and of the language. "Your fathers came from the setting sun, crossed the big river,[8] fought the people of the country, and took the land; and mine came from the red sky of the morning, over the salt lake, and did their work much after the fashion that had been set them by yours; then let God judge the matter between us, and friends spare their words!" "My fathers fought with the naked redmen!" returned the Indian sternly, in the same language. "Is there no difference, Hawkeye, between the stone-headed arrow of the warrior, and the leaden bullet with which you kill?" "There is reason in an Indian, though nature has made him with a red skin!" said the white man, shaking his head like one on whom such an appeal to his justice was not thrown away. For a moment he appeared to be conscious of having the worst of the argument, then, rallying again, he answered the objection of his antagonist in the best manner his limited information would allow: "I am no scholar, and I care not who knows it; but judging from what I have seen, at deer chases and squirrel hunts, of the sparks below, I should think a rifle in the hands of their grandfathers was not so dangerous as a hickory bow and a good flint-head might be, if drawn with Indian judgment, and sent by an Indian eye." "You have the story told by your fathers," returned the other, coldly waving his hand. "What say your old men? do they tell the young warriors, that the pale-faces met the redmen, painted for war and armed with the stone hatchet and wooden gun?" "I am not a prejudiced man, nor one who vaunts himself on his natural privileges, though the worst enemy I have on earth, and he is an Iroquois, daren't deny that I am genuine white," the scout replied, surveying, with secret satisfaction, the faded color of his bony and sinewy hand; "and I am willing to own that my people have many ways, of which, as an honest man, I can't approve. It is one of their customs to write in books what they have done and seen, instead of telling them in their villages, where the lie can be given to the face of a cowardly boaster, and the brave soldier can call on his comrades to witness for the truth of his words. In consequence of this bad fashion, a man who is too conscientious to misspend his days among the women, in learning the names of black marks, may never hear of the deeds of his fathers, nor feel a pride in striving to outdo them. For myself, I conclude the Bumppos could shoot, for I have a natural turn with a rifle, which must have been handed down from generation to generation, as, our holy commandments tell us, all good and evil gifts are bestowed; though I should be loth to answer for other people in such a matter. But every story has its two sides; so I ask you, Chingachgook, what passed, according to the traditions of the redmen, when our fathers first met?" A silence of a minute succeeded, during which the Indian sat mute; then, full of the dignity of his office, he commenced his brief tale, with a solemnity that served to heighten its appearance of truth. "Listen, Hawkeye, and your ear shall drink no lie. 'Tis what my fathers have said, and what the Mohicans have done." He hesitated a single instant, and bending a cautious glance toward his companion, he continued, in a manner that was divided between interrogation and assertion, "Does not this stream at our feet run towards the summer, until its waters grow salt, and the current flows upward?" "It can't be denied that your traditions tell you true in both these matters," said the white man; "for I have been there, and have seen them; though, why water, which is so sweet in the shade, should become bitter in the sun, is an alteration for which I have never been able to account." "And the current!" demanded the Indian, who expected his reply with that sort of interest that a man feels in the confirmation of testimony, at which he marvels even while he respects it; "the fathers of Chingachgook have not lied!" "The Holy Bible is not more true, and that is the truest thing in nature. They call this up-stream current the tide, which is a thing soon explained, and clear enough. Six hours the waters run in, and six hours they run out, and the reason is this: when there is higher water in the sea than in the river, they run in, until the river gets to be highest, and then it runs out again." "The waters in the woods, and on the great lakes, run downward until they lie like my hand," said the Indian, stretching the limb horizontally before him, "and then they run no more." "No honest man will deny it," said the scout, a little nettled at the implied distrust of his explanation of the mystery of the tides; "and I grant that it is true on the small scale, and where the land is level. But everything depends on what scale you look at things. Now, on the small scale, the 'arth is level; but on the large scale it is round. In this manner, pools and ponds, and even the great fresh-water lake, may be stagnant, as you and I both know they are, having seen them; but when you come to spread water over a great tract, like the sea, where the earth is round, how in reason can the water be quiet? You might as well expect the river to lie still on the brink of those black rocks a mile above us, though your own ears tell you that it is tumbling over them at this very moment!" If unsatisfied by the philosophy of his companion, the Indian was far too dignified to betray his unbelief. He listened like one who was convinced, and resumed his narrative in his former solemn manner. "We came from the place where the sun is hid at night, over great plains where the buffaloes live, until we reached the big river. There we fought the Alligewi, till the ground was red with their blood. From the banks of the big river to the shores of the salt lake, there was none to meet us. The Maquas followed at a distance. We said the country should be ours from the place where the water runs up no longer on this stream, to a river twenty suns' journey toward the summer. The land we had taken like warriors, we kept like men. We drove the Maquas into the woods with the bears. They only tasted salt at the licks; they drew no fish from the great lake; we threw them the bones." "All this I have heard and believe," said the white man, observing that the Indian paused: "but it was long before the English came into the country." "A pine grew then where this chestnut now stands. The first pale-faces who came among us spoke no English. They came in a large canoe, when my fathers had buried the tomahawk with the redmen around them. Then, Hawkeye," he continued, betraying his deep emotion only by permitting his voice to fall to those low, guttural tones, which rendered his language, as spoken at times, so very musical; "then, Hawkeye, we were one people, and we were happy. The salt lake gave us its fish, the wood its deer, and the air its birds. We took wives who bore us children; we worshipped the Great Spirit; and we kept the Maquas beyond the sound of our songs of triumph!" "Know you anything of your own family at that time?" demanded the white. "But you are a just man, for an Indian! and, as I suppose you hold their gifts, your fathers must have been brave warriors, and wise men at the council fire." "My tribe is the grandfather of nations, but I am an unmixed man. The blood of chiefs is in my veins, where it must stay forever. The Dutch landed, and gave my people the fire-water; they drank until the heavens and the earth seemed to meet, and they foolishly thought they had found the Great Spirit. Then they parted with their land. Foot by foot, they were driven back from the shores, until I, that am a chief and a sagamore, have never seen the sun shine but through the trees, and have never visited the graves of, my fathers!" "Graves bring solemn feelings over the mind," returned the scout, a good deal touched at the calm suffering of his companion; "and they often aid a man in his good intentions; though, for myself, I expect to leave my own bones unburied, to bleach in the woods, or to be torn asunder by the wolves. But where are to be found those of your race who came to their kin in the Delaware country, so many summers since?" "Where are the blossoms of those summers!--fallen, one by one: so all of my family departed, each in his turn, to the land of spirits. I am on the hill-top, and must go down into the valley; and when Uncas follows in my footsteps, there will no longer be any of the blood of the sagamores, for my boy is the last of the Mohicans." "Uncas is here!" said another voice, in the same soft, guttural tones, near his elbow; "who speaks to Uncas?" The white man loosened his knife in his leathern sheath, and made an involuntary movement of the hand towards his rifle, at this sudden interruption; but the Indian sat composed, and without turning his head at the unexpected sounds. At the next instant, a youthful warrior passed between them, with a noiseless step, and seated himself on the bank of the rapid stream. No exclamation of surprise escaped the father, nor was any question asked, or reply given, for several minutes; each appearing to await the moment when he might speak, without betraying womanish curiosity or childish impatience. The white man seemed to take counsel from their customs, and, relinquishing his grasp of the rifle, he also remained silent and reserved. At length Chingachgook turned his eyes slowly towards his son, and demanded,-- "Do the Maquas dare to leave the print of their moccasins in these woods?" "I have been on their trail," replied the young Indian, "and know that they number as many as the fingers of my two hands; but they lie hid, like cowards." "The thieves are outlying for scalps and plunder!" said the white man, whom we shall call Hawkeye, after the manner of his companions. "That bushy Frenchman, Montcalm, will send his spies into our very camp, but he will know what road we travel!" "Tis enough!" returned the father, glancing his eye towards the setting sun; "they shall be driven like deer from their bushes. Hawkeye, let us eat to-night, and show the Maquas that we are men to-morrow." "I am as ready to do the one as the other; but to fight the Iroquois 'tis necessary to find the skulkers; and to eat, 'tis necessary to get the game--talk of the devil and he will come; there is a pair of the biggest antlers I have seen this season, moving the bushes below the hill! Now, Uncas," he continued in a half whisper, and laughing with a kind of inward sound, like one who had learnt to be watchful, "I will bet my charger three times full of powder, against a foot of wampum, that I take him atwixt the eyes, and nearer to the right than to the left." "It cannot be!" said the young Indian, springing to his feet with youthful eagerness; "all but the tips of his horns are hid!" "He's a boy!" said the white man, shaking his head while he spoke, and addressing the father. "Does he think when a hunter sees a part of the creatur', he can't tell where the rest of him should be!" [Illustration: _Copyright by Charles Scribner's Sons_ UNCAS SLAYS A DEER _Avoiding the horns of the infuriated animal, Uncas darted to his side, and passed his knife across the throat_] Adjusting his rifle, he was about to make an exhibition of that skill, on which he so much valued himself, when the warrior struck up the piece with his hand, saying-- "Hawkeye! will you fight the Maquas?" "These Indians know the nature of the woods, as it might be by instinct!" returned the scout, dropping his rifle, and turning away like a man who was convinced of his error. "I must leave the buck to your arrow, Uncas, or we may kill a deer for them thieves, the Iroquois, to eat." The instant the father seconded this intimation by an expressive gesture of the hand, Uncas threw himself on the ground, and approached the animal with wary movements. When within a few yards of the cover, he fitted an arrow to his bow with the utmost care, while the antlers moved, as if their owner snuffed an enemy in the tainted air. In another moment the twang of the cord was heard, a white streak was seen glancing into the bushes, and the wounded buck plunged from the cover, to the very feet of his hidden enemy. Avoiding the horns of the infuriated animal, Uncas darted to his side, and passed his knife across the throat, when bounding to the edge of the river it fell, dyeing the waters with its blood. "'Twas done with Indian skill," said the scout, laughing inwardly, but with vast satisfaction; "and 'twas a pretty sight to behold! Though an arrow is a near shot, and needs a knife to finish the work." "Hugh!" ejaculated his companion, turning quickly, like a hound who scented game. "By the Lord, there is a drove of them!" exclaimed the scout, whose eyes began to glisten with the ardor of his usual occupation; "if they come within range of a bullet I will drop one, though the whole Six Nations should be lurking within sound! What do you hear, Chingachgook? for to my ears the woods are dumb." "There is but one deer, and he is dead," said the Indian, bending his body till his ear nearly touched the earth. "I hear the sounds of feet!" "Perhaps the wolves have driven the buck to shelter, and are following on his trail." "No. The horses of white men are coming!" returned the other, raising himself with dignity, and resuming his seat on the log with his former composure. "Hawkeye, they are your brothers; speak to them." "That will I, and in English that the king needn't be ashamed to answer," returned the hunter, speaking in the language of which he boasted; "but I see nothing, nor do I hear the sounds of man or beast; 'tis strange that an Indian should understand white sounds better than a man who, his very enemies will own, has no cross in his blood, although he may have lived with the redskins long enough to be suspected! Ha! there goes something like the cracking of a dry stick, too--now I hear the bushes move--yes, yes, there is a trampling that I mistook for the falls--and--but here they come themselves; God keep them from the Iroquois!" Q: Can you write an appropriate summary of the above paragraphs? A:"""
    
    # Expected answer key points (for accuracy assessment)
    expected_answer = """In another part of the forest by the river a few miles to the west, Hawkeye and Chingachgook appear to be waiting for someone as they talk with low voices. It is now afternoon. The Indian and the scout are attired according to their forest habits: Chingachgook with his semi-nude, war-painted body and scalping tuft of hair, his tomahawk, scalping knife, and short rifle; Hawkeye with his hunting shirt, skin cap, buckskin leggings, knife, pouch and horn, and long rifle. They discuss their respective forefathers, and Chingachgook relates the slow demise of his tribe of Mohicans so that only he and his son Uncas now remain. At the mention of his name, Uncas, a youthful warrior dressed much like Hawkeye, appears and says that he has been on the trail of the Maquas, another name for the Mengwe or Iroquois, their natural enemies. The antlers of a deer are seen in the distance, and Hawkeye is about to shoot the animal for food when the warrior warns him that a shot will warn the enemy. Just as Uncas kills it with an arrow, they hear the sounds of feet which Chingachgook recognizes as the horses of white men."""

    print(f"Prompt length: {len(tokenizer.encode(prompt))} tokens")
    
    # Test 1: Regular model without dynamic KV cache
    print("\n" + "="*80)
    print("TEST 1: REGULAR MODEL (No Dynamic KV Cache)")
    print("="*80)
    
    regular_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(regular_model.device)
    
    start_time = time.time()
    with torch.no_grad():
        regular_outputs = regular_model.generate(
            **inputs,
            max_new_tokens=32000,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )
    regular_time = time.time() - start_time
    
    # Measure memory usage
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        max_memory_regular = torch.cuda.max_memory_allocated() / 1024**3  # Convert to GB
        torch.cuda.reset_peak_memory_stats()
    else:
        max_memory_regular = 0
    
    regular_result = tokenizer.decode(regular_outputs[0], skip_special_tokens=True)
    regular_response = regular_result[len(prompt):]  # Extract only the model's response
    
    print(f"Generation time: {regular_time:.2f} seconds")
    print(f"Peak GPU memory: {max_memory_regular:.2f} GB")
    print(f"Total output length: {len(regular_outputs[0])} tokens")
    print(f"Response length: {len(tokenizer.encode(regular_response))} tokens")
    print("\nResponse:")
    print(regular_response)
    
    # Evaluate response with multiple metrics
    regular_metrics = evaluate_response(regular_response, expected_answer, prompt)
    print_evaluation_metrics(regular_metrics, "REGULAR MODEL")
    
    # Clean up
    del regular_model
    del regular_outputs
    torch.cuda.empty_cache()
    
    # Test 2: Model with dynamic KV cache
    print("\n" + "="*80)
    print("TEST 2: MODEL WITH DYNAMIC KV CACHE")
    print("="*80)
    
    dynamic_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True
    )
    
    # Create dynamic KV cache manager
    kv_manager = DynamicKVCacheManager(
        dynamic_model,
        decay_type="linear",
        importance_metric="attention",
        window_size=1024,
        decay_factor=0.95,
        importance_power=0.7,
        min_decay=0.2,
        enable_importance=True
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(dynamic_model.device)
    
    start_time = time.time()
    with torch.no_grad():
        dynamic_outputs = dynamic_model.generate(
            **inputs,
            max_new_tokens=32000,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.1
        )
    dynamic_time = time.time() - start_time
    
    # Measure memory usage
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        max_memory_dynamic = torch.cuda.max_memory_allocated() / 1024**3  # Convert to GB
        torch.cuda.reset_peak_memory_stats()
    else:
        max_memory_dynamic = 0
    
    dynamic_result = tokenizer.decode(dynamic_outputs[0], skip_special_tokens=True)
    dynamic_response = dynamic_result[len(prompt):]  # Extract only the model's response
    
    print(f"Generation time: {dynamic_time:.2f} seconds")
    print(f"Peak GPU memory: {max_memory_dynamic:.2f} GB")
    print(f"Total output length: {len(dynamic_outputs[0])} tokens")
    print(f"Response length: {len(tokenizer.encode(dynamic_response))} tokens")
    print("\nResponse:")
    print(dynamic_response)
    
    # Evaluate response with multiple metrics
    dynamic_metrics = evaluate_response(dynamic_response, expected_answer, prompt)
    print_evaluation_metrics(dynamic_metrics, "DYNAMIC KV CACHE MODEL")
    
    # Clean up
    kv_manager.remove_hooks()
    del dynamic_model
    del dynamic_outputs
    torch.cuda.empty_cache()
    
    # Performance comparison
    print("\n" + "="*80)
    print("COMPREHENSIVE PERFORMANCE COMPARISON")
    print("="*80)
    
    # Time and memory comparison
    time_diff = dynamic_time - regular_time
    time_percentage = (time_diff / regular_time) * 100
    memory_diff = max_memory_dynamic - max_memory_regular
    memory_percentage = (memory_diff / max_memory_regular) * 100
    
    print(f"Time difference: {time_diff:.2f} seconds ({time_percentage:+.2f}%)")
    print(f"Memory difference: {memory_diff:.2f} GB ({memory_percentage:+.2f}%)")
    
    if time_diff > 0:
        print("→ Regular model was faster")
    else:
        print("→ Dynamic KV cache model was faster")
    
    if memory_diff > 0:
        print("→ Regular model used less memory")
    else:
        print("→ Dynamic KV cache model used less memory")
    
    # Metrics comparison
    print("\nMETRICS COMPARISON:")
    print("-" * 40)
    
    metrics_comparison = {
        'ROUGE-1': (regular_metrics['rouge']['rouge1'], dynamic_metrics['rouge']['rouge1']),
        'ROUGE-2': (regular_metrics['rouge']['rouge2'], dynamic_metrics['rouge']['rouge2']),
        'ROUGE-L': (regular_metrics['rouge']['rougeL'], dynamic_metrics['rouge']['rougeL']),
        'BLEU': (regular_metrics['bleu'], dynamic_metrics['bleu']),
        'BERTScore F1': (regular_metrics['bertscore']['f1'], dynamic_metrics['bertscore']['f1']),
        'Factual Consistency': (regular_metrics['factual_consistency'], dynamic_metrics['factual_consistency']),
        'Word Overlap': (regular_metrics['word_overlap'], dynamic_metrics['word_overlap'])
    }
    
    for metric, (regular_val, dynamic_val) in metrics_comparison.items():
        diff = dynamic_val - regular_val
        percentage = (diff / regular_val) * 100 if regular_val != 0 else float('inf')
        better = "Dynamic" if diff > 0 else "Regular" if diff < 0 else "Equal"
        
        print(f"{metric}: Regular={regular_val:.4f}, Dynamic={dynamic_val:.4f}, "
              f"Difference={diff:+.4f} ({percentage:+.2f}%) → {better} is better")

def test_with_different_window_sizes():
    """Test different window sizes to find optimal configuration"""
    print("\n" + "="*80)
    print("TESTING DIFFERENT WINDOW SIZES")
    print("="*80)
    
    model_name = "google/gemma-3-1b-it"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    prompt = """Is photodynamic diagnosis using hypericin better than white-light cystoscopy for detecting superficial bladder carcinoma?<||||>To review the initial clinical results of photodynamic diagnosis (PDD) using hypericin (a new photosensitizer for PDD that helps to label flat urothelial tumours to facilitate biopsy) for the early detection of superficial bladder carcinoma, as flat noninvasive tumours of the bladder may be missed during conventional white-light cystoscopy (WLC) if there is bladder overdistension or ongoing cystinitis. Between 1 January 2001 and 30 October 2004, 41 consecutive patients (mean age 66.1 years, sd 9.1, range 46-81) had transurethral resection for bladder cancer. Hypericin was introduced intravesically for 2 h before cystoscopy. Immediately after WLC, fluorescence cystoscopy (FC) was used at the same location and the same bladder site inspected using violet light. FC findings, e.g. positive or negative red fluorescence, were documented for each specific bladder site examined, and the exact location sampled for biopsy. The mean (sd, range) bladder capacity of the patients was 431 (86, 300-650) mL. In all, 179 biopsies were taken from the 41 patients; urothelial cancers were found in 41% (74) and 80% (33) had macroscopically visible bladder tumours; 40% (71) of the biopsies were positive under FC and 86% (61) of the 71 FC-positive biopsies showed cancer on histology. Twenty-five biopsies (14%) were positive on FC but not WLC. PDD testing with hypericin had a sensitivity of 82% (61/74) and specificity of 91% (95/105), vs WLC, at 62% (46/74) and 98% (103/105), respectively. The PDD test had a positive predictive value of 86% (61/71) and a negative predictive value of 88% (95/108), vs 96% (46/48) and 79% (103/131), respectively for WLC. There were no reports of significant complications after the procedure.

Based on the information provided, please provide a comprehensive analysis answering whether photodynamic diagnosis using hypericin is better than white-light cystoscopy for detecting superficial bladder carcinoma."""
    
    expected_answer = """Based on the clinical results presented, photodynamic diagnosis (PDD) using hypericin appears to be better than white-light cystoscopy (WLC) for detecting superficial bladder carcinoma in terms of sensitivity, but not necessarily in all aspects.

The key findings from the study are:
1. PDD with hypericin showed higher sensitivity (82%) compared to WLC (62%), meaning it detected more true positive cases of bladder cancer.
2. PDD had slightly lower specificity (91%) compared to WLC (98%), meaning it had more false positives.
3. PDD identified 25 additional biopsies (14%) that were positive for cancer but missed by WLC.
4. The positive predictive value was lower for PDD (86%) than WLC (96%), but the negative predictive value was higher for PDD (88%) than WLC (79%).

Therefore, PDD with hypericin is better for detecting superficial bladder carcinoma when considering sensitivity and the ability to identify additional cancer cases that WLC misses. However, WLC maintains advantages in specificity and positive predictive value, meaning it has fewer false positives. The choice between techniques would depend on clinical priorities: if maximizing cancer detection is the priority, PDD with hypericin is superior; if minimizing false positives is more important, WLC might be preferred."""
    
    # Test different window sizes
    window_sizes = [512, 1024, 2048, 4096]
    
    results = []
    
    for window_size in window_sizes:
        print(f"\n--- Testing window size: {window_size} ---")
        
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        
        kv_manager = DynamicKVCacheManager(
            model,
            decay_type="linear",
            importance_metric="attention",
            window_size=window_size,
            decay_factor=0.95,
            importance_power=0.7,
            min_decay=0.2,
            enable_importance=True
        )
        
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=300,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id
            )
        gen_time = time.time() - start_time
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            max_memory = torch.cuda.max_memory_allocated() / 1024**3
            torch.cuda.reset_peak_memory_stats()
        else:
            max_memory = 0
        
        result = tokenizer.decode(outputs[0], skip_special_tokens=True)
        response = result[len(prompt):]
        
        # Evaluate response
        metrics = evaluate_response(response, expected_answer, prompt)
        
        print(f"Time: {gen_time:.2f}s, Memory: {max_memory:.2f}GB, Response length: {len(tokenizer.encode(response))} tokens")
        print(f"ROUGE-L: {metrics['rouge']['rougeL']:.4f}, BLEU: {metrics['bleu']:.4f}, BERTScore F1: {metrics['bertscore']['f1']:.4f}")
        
        results.append({
            "window_size": window_size,
            "time": gen_time,
            "memory": max_memory,
            "response": response,
            "metrics": metrics
        })
        
        # Clean up
        kv_manager.remove_hooks()
        del model
        torch.cuda.empty_cache()
    
    # Print summary
    print("\n" + "="*80)
    print("WINDOW SIZE COMPARISON SUMMARY")
    print("="*80)
    
    for result in results:
        print(f"Window {result['window_size']}: {result['time']:.2f}s, {result['memory']:.2f}GB, "
              f"ROUGE-L: {result['metrics']['rouge']['rougeL']:.4f}, BLEU: {result['metrics']['bleu']:.4f}")

if __name__ == "__main__":
    # Run the main performance test with long medical context
    test_long_context_performance()
    
    # Run additional tests with different window sizes
    test_with_different_window_sizes()