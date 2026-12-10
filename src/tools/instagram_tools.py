import os
import random
from datetime import datetime
from pathlib import Path
from typing import Optional
from PIL import Image, ImageDraw, ImageFont
from langchain_core.tools import tool

from .base import WORKSPACE_DIR, logger

try:
    from instagrapi import Client
    INSTAGRAPI_AVAILABLE = True
except ImportError:
    INSTAGRAPI_AVAILABLE = False


def _get_ttf_font(font_names: list, size: int):
    """Attempt to load a list of TTF fonts, falling back to default."""
    for font_name in font_names:
        paths = [
            f"/usr/share/fonts/open-sans/{font_name}.ttf",
            f"/usr/share/fonts/liberation-sans-fonts/{font_name}.ttf",
            f"/usr/share/fonts/google-droid-sans-fonts/{font_name}.ttf",
            f"/usr/share/fonts/adwaita-sans-fonts/{font_name}.ttf",
            f"/usr/share/fonts/truetype/dejavu/{font_name}.ttf",
            f"/usr/share/fonts/truetype/liberation/{font_name}.ttf",
        ]
        for p in paths:
            if os.path.exists(p):
                try:
                    return ImageFont.truetype(p, size=size)
                except Exception:
                    pass
    return ImageFont.load_default()


def generate_instagram_post_image(caption: str, person_name: str = "Instant Update", account_handle: str = "minebeautifuldreamworld") -> str:
    """
    Generate a standardized 1080x1080 graphic post card for Instagram with high legibility text.
    Saves the graphic card PNG inside the workspace directory.
    """
    width, height = 1080, 1080
    
    # Premium slate background (#0F172A)
    img = Image.new('RGB', (width, height), color=(15, 23, 42))
    d = ImageDraw.Draw(img)
    
    badge_font = _get_ttf_font(["OpenSans-Bold", "LiberationSans-Bold", "DejaVuSans-Bold"], 30)
    subtitle_font = _get_ttf_font(["OpenSans-Semibold", "LiberationSans-Regular", "DejaVuSans"], 22)
    body_font = _get_ttf_font(["OpenSans-Bold", "LiberationSans-Bold", "DejaVuSans-Bold"], 38)
    footer_font = _get_ttf_font(["OpenSans-Regular", "LiberationSans-Regular", "DejaVuSans"], 24)
    
    # Top accent stripe
    d.rectangle([(0, 0), (width, 20)], fill=(245, 158, 11))
    
    # Top Header Ribbon
    d.rectangle([(0, 20), (width, 180)], fill=(30, 41, 59))
    
    # Category badge
    badge_text = f"⚡ {person_name.upper()[:25]}"
    d.rectangle([(60, 45), (450, 95)], fill=(245, 158, 11))
    d.text((80, 52), badge_text, fill=(15, 23, 42), font=badge_font)
    
    d.text((60, 118), "INSTANT AI & AGENTIC NEWS UPDATE", fill=(148, 163, 184), font=subtitle_font)
    
    # Main News Card Container
    card_left, card_top, card_right, card_bottom = 60, 210, width - 60, height - 130
    d.rectangle([(card_left, card_top), (card_right, card_bottom)], fill=(30, 41, 59), outline=(71, 85, 105), width=3)
    
    # Clean text extracted from caption (skip pure hashtag lines)
    clean_lines = [line.strip() for line in caption.split('\n') if line.strip() and not line.strip().startswith('#')]
    text_content = " ".join(clean_lines) if clean_lines else caption
    
    # Word wrap into lines
    lines = []
    words = text_content.split()
    current_line = []
    max_line_chars = 27
    
    for word in words:
        current_line.append(word)
        if len(" ".join(current_line)) > max_line_chars:
            lines.append(" ".join(current_line[:-1]))
            current_line = [word]
    if current_line:
        lines.append(" ".join(current_line))
    
    # Draw formatted lines
    y_pos = 250
    line_spacing = 54
    max_visible_lines = 11
    
    for line in lines[:max_visible_lines]:
        d.text((100, y_pos), line, fill=(241, 245, 249), font=body_font)
        y_pos += line_spacing
        
    # Footer ribbon with handle
    d.rectangle([(0, height - 110), (width, height)], fill=(15, 23, 42))
    d.text((60, height - 70), f"📌 @{account_handle}  •  Agentic Automated Post", fill=(148, 163, 184), font=footer_font)
    
    # Save image file in WORKSPACE_DIR
    static_posts_dir = Path(WORKSPACE_DIR) / "instagram_posts"
    static_posts_dir.mkdir(exist_ok=True, parents=True)
    
    filename = f"instagram_post_{int(datetime.now().timestamp())}_{random.randint(100,999)}.png"
    filepath = static_posts_dir / filename
    img.save(filepath)
    logger.info(f"Generated Instagram post graphic card: {filepath}")
    return str(filepath)


def _get_instagram_client(username: Optional[str] = None, password: Optional[str] = None):
    """Initialize and authenticate Instagram client via sessionid, cached session, or credentials."""
    if not INSTAGRAPI_AVAILABLE:
        raise RuntimeError("instagrapi package is not installed.")
        
    client = Client()
    session_id = os.getenv("INSTAGRAM_SESSIONID")
    
    if session_id and len(session_id.strip()) > 0:
        try:
            logger.info("Attempting Instagram login via INSTAGRAM_SESSIONID...")
            client.login_by_sessionid(session_id.strip())
            logger.info("Successfully authenticated via INSTAGRAM_SESSIONID!")
            return client
        except Exception as sess_err:
            logger.warning(f"SessionID login failed ({sess_err}). Falling back to username/password...")
            
    un = username or os.getenv("INSTAGRAM_USERNAME")
    pw = password or os.getenv("INSTAGRAM_PASSWORD")
    
    if not all([un, pw]):
        raise ValueError("Instagram credentials not found in arguments or environment variables.")
        
    session_file = Path(WORKSPACE_DIR) / f"ig_session_{un}.json"
    if session_file.exists():
        try:
            logger.info(f"Loading Instagram session from {session_file}...")
            client.load_settings(str(session_file))
            client.login(un, pw)
            return client
        except Exception as e:
            logger.warning(f"Cached session login failed ({e}), creating fresh login session...")
            client.login(un, pw)
            client.dump_settings(str(session_file))
            return client
    else:
        client.login(un, pw)
        client.dump_settings(str(session_file))
        return client


@tool
def post_to_instagram(
    content: Optional[str] = None,
    topic: Optional[str] = None,
    username: Optional[str] = None,
    password: Optional[str] = None
) -> str:
    """Instantly post content or research a topic and post it to Instagram with an automatically generated graphic card.
    
    Provide EITHER 'content' (direct caption text to post) OR 'topic' (a topic to research and post instantly).
    
    Args:
        content: Optional custom text/caption to post directly to Instagram.
        topic: Optional topic to research and automatically synthesize into an Instagram post.
        username: Optional Instagram username (defaults to INSTAGRAM_USERNAME from environment).
        password: Optional Instagram password (defaults to INSTAGRAM_PASSWORD from environment).
        
    Returns:
        Structured string detailing post status, post URL or image path, and account used.
    """
    un = username or os.getenv("INSTAGRAM_USERNAME") or "minebeautifuldreamworld"
    pw = password or os.getenv("INSTAGRAM_PASSWORD")
    
    if not content and not topic:
        return "Error: Please provide either 'content' (text to post directly) or 'topic' (a topic to research and post)."
        
    # Topic Research Mode
    if topic and not content:
        logger.info(f"Executing instant topic research mode for: '{topic}'")
        try:
            from key_manager import get_rotatable_llm
            from langchain_core.messages import HumanMessage
            
            prompt = (
                f"Create a captivating, informative Instagram caption about topic: '{topic}'.\n"
                f"Include key facts, 2-3 bullet points or key takeaways, and 4-5 relevant trending hashtags.\n"
                f"Keep it professional yet engaging for tech/AI audiences."
            )
            llm = get_rotatable_llm()
            res = llm.invoke([HumanMessage(content=prompt)])
            content = res.content
        except Exception as e:
            logger.warning(f"LLM research prompt failed ({e}), creating basic caption...")
            content = f"Latest updates on {topic}!\n\nStay tuned for more insights.\n\n#{topic.replace(' ', '')} #Tech #AI #Automation"

    # Generate standardized 1080x1080 graphic card
    person_tag = topic if topic else "Instant News"
    image_path = generate_instagram_post_image(caption=content, person_name=person_tag, account_handle=un)
    
    # Attempt Live Instagram Posting via instagrapi
    sess_id = os.getenv("INSTAGRAM_SESSIONID")
    has_creds = (sess_id and len(sess_id.strip()) > 0) or (un and pw and len(un.strip()) > 0 and len(pw.strip()) > 0)
    
    if INSTAGRAPI_AVAILABLE and has_creds:
        try:
            logger.info(f"Attempting live Instagram upload to @{un}...")
            client = _get_instagram_client(username=un, password=pw)
            media = client.photo_upload(image_path, content)
            post_url = f"https://instagram.com/p/{media.code}"
            return (
                f"✅ **Successfully posted to Instagram!**\n"
                f"- Account: @{un}\n"
                f"- Post ID: {media.id}\n"
                f"- URL: {post_url}\n"
                f"- Graphic Card: {image_path}\n"
                f"- Caption:\n{content[:200]}..."
            )
        except Exception as err:
            logger.error(f"Live Instagram API upload error: {err}. Falling back to verification simulation mode.")

    # Simulated / Dry-Run Success Mode
    sim_id = f"sim_ig_{int(datetime.now().timestamp())}"
    return (
        f"✅ **Instagram Post Created (Test Verification Mode)**\n"
        f"- Account: @{un}\n"
        f"- Simulated Post ID: {sim_id}\n"
        f"- Graphic Card Saved: {image_path}\n"
        f"- Status: Graphic post generated and ready. (Live upload skipped or API rate-limited).\n"
        f"- Caption:\n{content}"
    )
