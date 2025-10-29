import json
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from llm_helper import llm


def process_posts(raw_file_path, processed_file_path="data/processed_posts.json"):
    enriched_posts = []
    with open(raw_file_path, encoding='utf-8') as file:
        posts = json.load(file)
        for post in posts:
            metadata = extract_metadata(post['text'])
            post_with_metadata = post | metadata
            enriched_posts.append(post_with_metadata)

    unified_tags = get_unified_tags(enriched_posts)

    for post in enriched_posts:
        current_tags = post['tags']
        new_tags = {unified_tags.get(tag, tag) for tag in current_tags}
        post['tags'] = list(new_tags)

    with open(processed_file_path, encoding='utf-8', mode="w") as outfile:
        json.dump(enriched_posts,outfile, indent=4)


def get_unified_tags(posts_with_metadata):
    unique_tags = set()
    for post in posts_with_metadata:
        unique_tags.update(post['tags'])

    unique_tags_list = ', '.join(unique_tags)

    template = """I will give you a list of tags extracted from LinkedIn posts. You need to unify them with the following requirements:

    1. Tags are unified and merged to create a shorter, cleaner list
    2. Similar meaning tags should be mapped to a single, professional tag
    3. Each unified tag should follow Title Case convention (First Letter Capital, Space Between Words)
    4. Output should be a JSON mapping of original tag -> unified tag
       For example: {{"job seekers":"Job Search","job hunt":"Job Search","inspiration":"Motivation","fake jobs":"Job Scam"}}
    5. No preamble, just return the JSON

    Examples of unification:
    - "job seekers", "jobsearch", "job hunt" -> "Job Search"
    - "CareerAdvice", "career advice", "career tips" -> "Career Advice"
    - "MentalHealth", "mental health", "burnout" -> "Mental Health"
    - "Women Empowerment", "gender equality" -> "Women Empowerment"
    - "AI", "artificial intelligence", "chatbots" -> "Artificial Intelligence"
    - "motivation", "inspiration", "motivational" -> "Motivation"
    - "job scam", "employment scam", "fake jobs", "recruitment fraud" -> "Job Scam"
    - "SelfDiscovery", "self discovery", "personal growth", "self improvement", "introspection" ->"Self Discovery"
    - "humanity", "insaniyat", "empathy" -> "Humanity"
    - "attrition", "employee turnover", "retention", "quit", "leaving jobs" -> "Attrition"
    - "vulnerability", "authenticity", "genuine" -> "Vulnerability"

    Here are the tags to unify: {tags}
    """
    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={'tags': str(unique_tags_list)})
    try:
         json_parser = JsonOutputParser()
         res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse jobs.")
    return res


def extract_metadata(post):
    template = '''
    You are given LinkedIn post. You need to extract number of lines, language of the post and tags.
    1. Return a valid JSON. No preamble.
    2. JSON object should have exactly  three keys: line_count, language and tags.
    3. Tags is an array of text tags. Extract maximum two tags.
    4. Language should be English or Hinglish (Hinglish means hindi + english)

    Here is the actual post on which you need to perform this task:
    {post}
    '''
    pt = PromptTemplate.from_template(template)
    chain = pt | llm
    response = chain.invoke(input={'post': post})
 
    try:
         json_parser = JsonOutputParser()
         res = json_parser.parse(response.content)
    except OutputParserException:
        raise OutputParserException("Context too big. Unable to parse jobs.")
    return res



if __name__ == "__main__":
    process_posts("data/raw_posts.json", "data/processed_posts.json")
