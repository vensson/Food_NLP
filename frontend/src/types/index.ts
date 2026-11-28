export interface FoodCategory {
  id: number;
  name: string;
  slug: string;
  description?: string;
  image_url?: string;
}

export interface FoodItem {
  id: number;
  name: string;
  slug: string;
  description: string;
  price: number;
  image_url: string;
  category_name: string;
  category_slug?: string;
  item_type?: 'FOOD' | 'DRINK';
  is_available: boolean;
  serving_size: string;
  preparation_time: number;
  food_style?: string;
  diet_type?: string;
  spicy_level?: string;
  spicy_level_name?: string;
  temperature?: string;
  flavors: string[];
  ingredients: string[];
  allergens: string[];
  cross_contamination_warning?: string;
  rating_avg: number;
  rating_count: number;
}

export interface CartItem {
  id: number;
  food_id: number;
  name: string;
  image_url: string;
  quantity: number;
  unit_price: number;
  subtotal: number;
  note?: string;
}

export interface CartState {
  items: CartItem[];
  total_amount: number;
  total_items: number;
}

