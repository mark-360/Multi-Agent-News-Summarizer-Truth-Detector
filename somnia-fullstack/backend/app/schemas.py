from typing import Literal, Optional
from pydantic import BaseModel, Field


class FlaggedExcerpt(BaseModel):
    quote: str
    phrase: str
    technique: str


class ExtractedClaim(BaseModel):
    claim: str
    status: Literal["Supported", "Contradicted"]
    evidence_label: str
    evidence_url: str = ""


class CorroboratingArticle(BaseModel):
    source: str
    title: str
    url: str = ""
    summary: str = ""
    published_at: str = ""


class StorySummaryItem(BaseModel):
    id: str
    external_id: str
    category: str
    title: str
    nutshell: str
    source_name: str
    truth_score: int = Field(ge=0, le=100)
    is_propaganda: bool
    published_at: str
    reads_count: int = 0
    image_url: Optional[str] = None
    image_attribution: Optional[str] = None


class StoryDetail(StorySummaryItem):
    summary: str
    full_text: Optional[str] = None
    corroboration: int = 1
    flagged_excerpts: list[FlaggedExcerpt] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)
    articles: list[CorroboratingArticle] = Field(default_factory=list)
    url: Optional[str] = None


class FeedResponse(BaseModel):
    stories: list[StorySummaryItem]
    most_read: list[StorySummaryItem]
    daily_picture: list[StorySummaryItem]
    available_categories: list[str] = Field(default_factory=list)
    rate_limit_remaining: Optional[int] = None


class EssentialGroup(BaseModel):
    heading: str
    bullets: list[str]
    lead_story_id: Optional[str] = None


class SummaryResponse(BaseModel):
    date_label: str
    lead_category: str
    essential_story_groups: list[EssentialGroup]
    daily_picture: list[StorySummaryItem]
    behind_the_claims: list[StorySummaryItem]


class CheckUrlRequest(BaseModel):
    url: str


class UrlCheckResponse(BaseModel):
    id: str
    url: str
    domain: str
    category: str = "general"
    title: str
    nutshell: str
    summary: str
    truth_score: int = Field(ge=0, le=100)
    is_propaganda: bool
    flagged_excerpts: list[FlaggedExcerpt] = Field(default_factory=list)
    claims: list[ExtractedClaim] = Field(default_factory=list)
    created_at: str
    image_url: Optional[str] = None
    image_attribution: Optional[str] = None


class SourceDirectoryItem(BaseModel):
    slug: str
    name: str
    category: str
    lang: str = "en"
    country: str = "INTL"
    stories_read: int
    avg_truth_score: int = Field(ge=0, le=100)
    propaganda_rate: int = Field(ge=0, le=100)
    common_framing: str


class SourcesResponse(BaseModel):
    sources: list[SourceDirectoryItem]


class FishingStoryRedacted(BaseModel):
    """Strictly omits truth_score and is_propaganda so players cannot peek."""

    id: str
    title: str
    nutshell: str
    category: str


class FishingCatchEntry(BaseModel):
    story_id: str
    title: str
    truth_score: int
    is_propaganda: bool
    fish_type: Literal["blue", "coral", "mint"]
    correct: bool
    caught_at: str


class FishingStatsResponse(BaseModel):
    client_id: str
    streak: int = 0
    caught_count: int = 0
    correct_count: int = 0
    catch_log: list[FishingCatchEntry] = Field(default_factory=list)


class FishingGuessRequest(BaseModel):
    client_id: str
    story_id: str
    guess_propaganda: bool


class FishingGuessResponse(BaseModel):
    correct: bool
    truth_score: int
    is_propaganda: bool
    fish_type: Literal["blue", "coral", "mint"]
    stats: FishingStatsResponse


class FeedbackRequest(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    text: str = Field(default="", max_length=20000)
    url: str = ""
    model_is_propaganda: bool
    model_truth_score: int = Field(default=50, ge=0, le=100)
    human_is_propaganda: bool
    reviewer_note: str = Field(default="", max_length=500)


class FeedbackItem(BaseModel):
    id: str
    title: str
    text: str
    url: str
    model_is_propaganda: bool
    model_truth_score: int
    human_is_propaganda: bool
    agreed_with_model: bool
    reviewer_note: str
    exported_for_retrain: bool
    created_at: str
